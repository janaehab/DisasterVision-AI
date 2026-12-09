#!/usr/bin/env python3
"""Train E10 repeated-seed E03 and E04 Siamese ResNet18 models with frozen TRAIN/VAL indices and verified paired crop caches.

This script deliberately refuses the original TEST and cross-event held-out splits.
Develop on local CPU; execute full experiments with a GPU when available.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import islice
from tqdm import tqdm
import json
import math
import os
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, resnet18, resnet34,
)

from xbd_dataset import make_loader
from train_xbd_early_fusion import EarlyFusionDataset

CLASS_NAMES = ("no-damage", "minor-damage", "major-damage", "destroyed")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Controls obvious nondeterminism, but exact bitwise reproducibility
    # still varies by hardware and library versions.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class SiameseResNet18(nn.Module):
    """Shared encoder; fuse post-event appearance and absolute temporal difference."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.fc = nn.Linear(2 * features, 4)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError("Expected concatenated pre/post RGB crops: [B, 6, H, W]")
        pre, post = images[:, :3], images[:, 3:]
        # One shared encoder call: joint batch-normalization statistics for both views.
        features = self.encoder(torch.cat((pre, post), dim=0))
        pre_f, post_f = features.chunk(2, dim=0)
        return self.fc(torch.cat((post_f, (post_f - pre_f).abs()), dim=1))


class MultiScaleSiameseResNet18(nn.Module):
    """Retain E03's deep features and add shallow, spatially aware differences."""
    stage_channels = (64, 128, 256, 512)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.fc = nn.Linear(2 * sum(self.stage_channels), 4)

    def fused_features(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError("Expected concatenated pre/post RGB crops: [B, 6, H, W]")
        pre, post = images[:, :3], images[:, 3:]
        # Same joint batch-normalization statistics as E03.
        e = self.encoder
        x = torch.cat((pre, post), dim=0)
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        shallow = []
        for stage in (e.layer1, e.layer2, e.layer3):
            x = stage(x)
            pre_map, post_map = x.chunk(2, dim=0)
            # Calculate absolute differences BEFORE pooling, so spatially
            # opposite changes cannot cancel in the global feature average.
            post_vec = e.avgpool(post_map).flatten(1)
            change_vec = e.avgpool((post_map - pre_map).abs()).flatten(1)
            shallow.extend((post_vec, change_vec))
        # Keep the exact E03 deep feature calculation, including pooling first.
        x = e.layer4(x)
        pre_vec, post_vec = e.avgpool(x).flatten(1).chunk(2, dim=0)
        deep = (post_vec, (post_vec - pre_vec).abs())
        return torch.cat((*deep, *shallow), dim=1)

    def forward(self, images):
        return self.fc(self.fused_features(images))


def make_model(architecture: str = "multiscale_siamese_resnet18", pretrained: bool = True) -> nn.Module:
    if architecture == "siamese_resnet18":
        return SiameseResNet18(pretrained=pretrained)
    if architecture == "multiscale_siamese_resnet18":
        return MultiScaleSiameseResNet18(pretrained=pretrained)
    raise ValueError(f"Unsupported E10 architecture: {architecture}")


def confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Always return all four classes, even if some are absent from a small batch."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError("Predictions and labels must be matching 1D arrays")
    if not len(y_true):
        raise ValueError("Cannot evaluate empty labels")
    if np.any((y_true < 0) | (y_true > 3) | (y_pred < 0) | (y_pred > 3)):
        raise ValueError("Label outside 0..3")
    confusion = np.bincount(4 * y_true + y_pred, minlength=16).reshape(4, 4)
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) > 0)
    return {
        "samples": int(len(y_true)),
        "accuracy": float(tp.sum() / len(y_true)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "confusion_matrix_true_rows_pred_columns": confusion.tolist(),
        "per_class": {
            name: {
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
    }


def compute_class_weights(rows: list[dict], mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    if mode != "sqrt_inverse":
        raise ValueError("Unknown class weight method")
    counts = np.bincount(np.array([int(r["label_id"]) for r in rows]), minlength=4)
    if np.any(counts == 0):
        raise ValueError("Class-weighted training requires all four labels in the training index")
    w = np.sqrt(float(counts.sum()) / counts.astype(np.float64))
    w = w / w.mean()  # only scale, not relative weights, changes
    return torch.tensor(w, dtype=torch.float32)


def run_epoch(model, loader, criterion, device, *, optimizer=None, scaler=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    all_truth: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    total_loss, total_samples = 0.0, 0
    since = time.perf_counter()
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        n_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
        batches = loader if max_batches is None else islice(loader, n_batches)
        progress = tqdm(batches, total=n_batches, desc="Train" if training else "Validation", mininterval=2)
        for batch in progress:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
            batch_size = labels.shape[0]
            total_samples += batch_size
            total_loss += float(loss.detach()) * batch_size
            all_truth.append(labels.detach().cpu().numpy())
            all_pred.append(logits.detach().argmax(dim=1).cpu().numpy())
            if not np.isfinite(total_loss):
                raise FloatingPointError("Non-finite loss")
            progress.set_postfix(loss=f"{total_loss/total_samples:.4f}",
                                 samples_per_sec=f"{total_samples/max(time.perf_counter()-since, 1e-6):.1f}", refresh=False)
    if total_samples == 0:
        raise ValueError("Empty loader")
    metrics = confusion_metrics(np.concatenate(all_truth), np.concatenate(all_pred))
    metrics["loss"] = total_loss / total_samples
    metrics["seconds"] = round(time.perf_counter() - since, 1)
    metrics["samples_per_second"] = total_samples / max(time.perf_counter() - since, 1e-6)
    return metrics


def atomic_checkpoint(target: Path, payload: dict):
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def upload_epoch_backup(output: Path, epoch: int, dataset_id: str) -> None:
    """Upload a private version, then verify the new marker and file listing.

    File listing is not an integrity check. SHA256 manifest allows independent
    verification after download. A failed backup stops training after the local
    checkpoint has been committed.
    """
    import subprocess
    import tempfile
    import shutil
    import uuid

    files = ["latest_checkpoint.pt", "best_model.pt", "best_validation.json",
             "latest_validation.json", "history.jsonl", "config.json"]
    print(f"Backing up epoch {epoch} to Kaggle...", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        stage = Path(directory)
        for name in files:
            shutil.copy2(output / name, stage / name)
        trainer_name = "train_xbd_multiseed.py"
        shutil.copy2(Path(__file__).resolve(), stage / trainer_name)
        files.append(trainer_name)
        manifest = {}
        for name in files:
            h = hashlib.sha256()
            with (stage / name).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            manifest[name] = h.hexdigest()
        (stage / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        files.append("sha256_manifest.json")
        metadata = {"title": "DisasterVision " + dataset_id.split("/", 1)[1].removeprefix("disastervision-").removesuffix("-checkpoints").upper() + " Checkpoints", "id": dataset_id,
                    "licenses": [{"name": "other"}]}
        (stage / "dataset-metadata.json").write_text(json.dumps(metadata))
        marker = f"epoch_{epoch:02d}_{uuid.uuid4().hex[:8]}.txt"
        (stage / marker).write_text(str(epoch))
        subprocess.run(["kaggle", "datasets", "version", "-p", str(stage),
                        "-m", f"{dataset_id} completed epoch {epoch}", "-t"],
                       check=True, timeout=900)
        for _ in range(30):
            result = subprocess.run(["kaggle", "datasets", "files", dataset_id],
                                    capture_output=True, text=True, timeout=60)
            if (result.returncode == 0 and marker in result.stdout
                    and all(name in result.stdout for name in files)):
                print(f"PERSISTENT BACKUP VERIFIED: epoch {epoch}", flush=True)
                return
            time.sleep(10)
        raise RuntimeError("Remote checkpoint listing not verified; local checkpoint remains saved.")


def train_main():
    parser = argparse.ArgumentParser(description="E10 repeated-seed E03/E04 comparison")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--protocol", choices=("standard", "cross"), default="cross")
    parser.add_argument("--architecture", choices=("siamese_resnet18", "multiscale_siamese_resnet18"), default="multiscale_siamese_resnet18")
    parser.add_argument("--weights", choices=("imagenet", "random"), default="imagenet")
    parser.add_argument("--class-weighting", choices=("none",), default="none")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--context-scale", type=float, default=1.5)
    parser.add_argument("--min-base", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output", type=Path, required=True,
                        help="New artifact directory, or existing directory with --resume.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt in output directory")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--preflight-batches", type=int, default=0, help="Run only N training batches; do not write experiment artifacts")
    parser.add_argument("--backup-dataset", type=str, default=None,
                        help="Dedicated private E10 checkpoint dataset; required for full training")
    args = parser.parse_args()
    model_id = "e03" if args.architecture == "siamese_resnet18" else "e04"
    if args.seed not in (123, 2026):
        parser.error("E10 uses two new seeds: 123 and 2026; original seed 42 is already complete")
    expected_slug = f"disastervision-e10-{model_id}-s{args.seed}-checkpoints"
    if not args.preflight_batches and not args.backup_dataset:
        parser.error("Full E10 training requires a dedicated private checkpoint dataset")
    if args.backup_dataset:
        import re
        if not re.fullmatch(r"[A-Za-z0-9_-]+/" + re.escape(expected_slug), args.backup_dataset):
            parser.error(f"Use owner/{expected_slug}, never a previous experiment dataset")
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.patience < 1 or args.workers < 0:
        parser.error("Invalid training hyperparameters")
    expected = dict(protocol="cross", weights="imagenet", epochs=20, batch_size=64,
                    lr=0.0001, weight_decay=0.0001, patience=5, workers=4,
                    context_scale=1.5, min_base=32, image_size=224, gpus=1)
    for key, value in expected.items():
        if getattr(args, key) != value:
            parser.error(f"E10 requires --{key.replace('_', '-')} {value} to match the original runs")
    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if args.preflight_batches < 0 or (args.resume and args.preflight_batches):
        parser.error("Invalid preflight/resume combination")
    if args.resume and not (output / "latest_checkpoint.pt").is_file():
        parser.error("Resume requires latest_checkpoint.pt in output directory")
    if output.exists() and not args.resume and not args.preflight_batches:
        parser.error(f"Output directory already exists: {output}. Use --resume or a new name.")
    train_index = root / "building_indices" / f"{args.protocol}_train.csv"
    val_index = root / "building_indices" / f"{args.protocol}_val.csv"
    for path in (train_index, val_index):
        if not path.is_file():
            parser.error(f"Missing full index: {path}. Generate it first (without --max-scenes).")
    set_seed(args.seed)
    train_ds = EarlyFusionDataset(root, train_index, mode="paired", augment=True,
                                  image_size=args.image_size, context_scale=args.context_scale,
                                  min_base=args.min_base)
    val_ds = EarlyFusionDataset(root, val_index, mode="paired", augment=False,
                                image_size=args.image_size, context_scale=args.context_scale,
                                min_base=args.min_base)
    # Avoid validating on a subset of the train scenes, irrespective of CSV metadata.
    train_scenes = {r["scene_id"] for r in train_ds.rows}
    val_scenes = {r["scene_id"] for r in val_ds.rows}
    if train_scenes & val_scenes:
        raise ValueError("Training and validation share scene IDs")
    label_counts = Counter(int(r["label_id"]) for r in train_ds.rows)
    print("Training buildings:", len(train_ds), "class counts:", {CLASS_NAMES[i]: label_counts[i] for i in range(4)})
    print("Validation buildings:", len(val_ds))
    weights = compute_class_weights(train_ds.rows, args.class_weighting)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CPU detected. Full training may be very slow; prefer GPU Colab.")
    if args.gpus == 2 and torch.cuda.device_count() < 2:
        parser.error("Two GPUs requested but not available")
    base_model = make_model(args.architecture, pretrained=(args.weights == "imagenet" and not args.resume)).to(device)
    model = nn.DataParallel(base_model, device_ids=[0, 1]) if args.gpus == 2 else base_model
    criterion = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    if args.preflight_batches:
        loader = make_loader(train_ds, batch_size=args.batch_size, num_workers=args.workers,
                             seed=args.seed, shuffle=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        metrics = run_epoch(model, loader, criterion, device, optimizer=optimizer, scaler=scaler,
                            max_batches=args.preflight_batches)
        print("Real-data training preflight PASSED:", json.dumps(metrics, indent=2))
        if device.type == "cuda":
            print("Peak allocated GPU memory MiB:", [round(torch.cuda.max_memory_allocated(i)/2**20, 1) for i in range(args.gpus)])
        print("No experiment artifacts written. Preflight weights are discarded.")
        return
    signature = {k: getattr(args, k) for k in (
        "protocol", "architecture", "weights", "class_weighting", "epochs", "batch_size", "lr",
        "weight_decay", "patience", "seed", "workers", "context_scale", "min_base", "image_size", "gpus")}
    signature.update(fusion=("post_absdiff" if model_id == "e03" else "deep_post_absdiff_plus_shallow_post_spatial_absdiff_v1"), input_mode="siamese_pre_post", encoder_initialization="imagenet_rgb_shared" if args.weights == "imagenet" else "random",
                     train_index_sha256=hashlib.sha256(train_index.read_bytes()).hexdigest(),
                     val_index_sha256=hashlib.sha256(val_index.read_bytes()).hexdigest())
    config = vars(args).copy()
    config.update(fusion=signature["fusion"], input_mode="siamese_pre_post", encoder_initialization=signature["encoder_initialization"], root=str(root), output=str(output), train_index=str(train_index),
                  val_index=str(val_index), device=device.type,
                  torch_version=torch.__version__,
                  train_buildings=len(train_ds), val_buildings=len(val_ds),
                  class_names=CLASS_NAMES,
                  class_counts={CLASS_NAMES[i]: label_counts[i] for i in range(4)},
                  class_weights=weights.tolist() if weights is not None else None,
                  created_utc=datetime.now(timezone.utc).isoformat())
    best_f1, best_epoch, no_improvement = -1.0, 0, 0
    history = []
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(output / "latest_checkpoint.pt", map_location="cpu", weights_only=True)
        if ckpt["signature"] != signature:
            raise ValueError("Resume configuration or index hashes differ from checkpoint")
        base_model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        best_f1, best_epoch, no_improvement = ckpt["best_f1"], ckpt["best_epoch"], ckpt["no_improvement"]
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1
        # Recover derived logs and best model from the committed checkpoint.
        best_payload = ckpt["best_payload"]
        atomic_checkpoint(output / "best_model.pt", best_payload)
        (output / "best_validation.json").write_text(json.dumps(history[best_epoch-1]["validation"], indent=2)+"\n")
        (output / "latest_validation.json").write_text(json.dumps(history[-1]["validation"], indent=2)+"\n")
        (output / "history.jsonl").write_text("".join(json.dumps(r)+"\n" for r in history))
        print(f"Resuming from epoch {start_epoch}")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n", encoding="utf-8")
    print("Model:", args.architecture, "weights:", args.weights, "device:", device.type)
    for epoch in range(start_epoch, args.epochs + 1):
        if no_improvement >= args.patience:
            break
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        # Epoch-specific seeds let us reconstruct the shuffle on epoch-boundary resume.
        set_seed(args.seed + epoch - 1)
        train_loader = make_loader(train_ds, batch_size=args.batch_size, num_workers=args.workers,
                                   seed=args.seed + epoch - 1, shuffle=True)
        val_loader = make_loader(val_ds, batch_size=args.batch_size, num_workers=args.workers,
                                 seed=args.seed, shuffle=False)
        lr_used = float(optimizer.param_groups[0]["lr"])
        train_m = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler)
        val_m = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        record = {"epoch": epoch, "train": train_m, "validation": val_m,
                  "lr": lr_used, "next_lr": float(optimizer.param_groups[0]["lr"])}
        history.append(record)
        print(f"Epoch {epoch:02d}: train loss={train_m['loss']:.4f} macro-F1={train_m['macro_f1']:.4f} | "
              f"val loss={val_m['loss']:.4f} macro-F1={val_m['macro_f1']:.4f} "
              f"minor-recall={val_m['per_class']['minor-damage']['recall']:.4f} "
              f"({train_m['seconds']+val_m['seconds']:.0f}s)", flush=True)
        if val_m["macro_f1"] > best_f1 + 1e-8:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            no_improvement = 0
            best_payload = {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()},
                "architecture": args.architecture,
                "class_names": CLASS_NAMES,
                "epoch": epoch,
                "validation_macro_f1": best_f1,
                "pretrained_initialization": args.weights,
                "input_mode": "siamese_pre_post",
                "fusion": signature["fusion"],
                "encoder_initialization": signature["encoder_initialization"],
                "crop_config": {"image_size": args.image_size, "context_scale": args.context_scale,
                                "min_base": args.min_base},
            }
        else:
            no_improvement += 1
        atomic_checkpoint(output / "latest_checkpoint.pt", {
            "epoch": epoch, "model_state_dict": base_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_f1": best_f1, "best_epoch": best_epoch, "no_improvement": no_improvement,
            "signature": signature, "history": history, "best_payload": best_payload,
        })
        if best_epoch == epoch:
            atomic_checkpoint(output / "best_model.pt", best_payload)
            (output / "best_validation.json").write_text(json.dumps(val_m, indent=2) + "\n", encoding="utf-8")
        (output / "latest_validation.json").write_text(json.dumps(val_m, indent=2) + "\n", encoding="utf-8")
        (output / "history.jsonl").write_text("".join(json.dumps(r)+"\n" for r in history), encoding="utf-8")
        print("Epoch checkpoint saved:", output / "latest_checkpoint.pt", flush=True)
        upload_epoch_backup(output, epoch, args.backup_dataset)
        if no_improvement >= args.patience:
            print(f"Early stopping: {args.patience} epochs without improved validation macro-F1")
            break
    print(f"COMPLETE: best validation macro-F1={best_f1:.4f} at epoch {best_epoch}")
    print("Artifacts:", output)
    print("No original test or event-held-out scenes were accessed.")



if __name__ == "__main__":
    train_main()
