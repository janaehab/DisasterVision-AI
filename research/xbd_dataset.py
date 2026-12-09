#!/usr/bin/env python3
"""PyTorch Dataset for xBD building-level damage classification.

Consumes a CSV created by build_xbd_building_index.py. Crops are generated
on demand. Same coordinates and geometric augmentations are applied to both
images. Returns one label per building, not one per 1024x1024 scene.
"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from build_xbd_building_index import LABEL_TO_ID, locate_training_assets, load_frozen_scenes

IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).reshape(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).reshape(3, 1, 1)


@lru_cache(maxsize=12)
def _read_rgb(path: str) -> Image.Image:
    # Per-worker small LRU cache. Images are immutable during training.
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.load()  # Complete decode (the earlier audit checked PNG headers only)
    return image


def compute_crop_box(row: dict, *, context_scale: float, min_base: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (float(row[k]) for k in ("x0", "y0", "x1", "y1"))
    if any(not math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid indexed building bounding box")
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(1, math.ceil(max(x1 - x0, y1 - y0, min_base) * context_scale))
    left = math.floor(cx - side / 2)
    top = math.floor(cy - side / 2)
    return left, top, left + side, top + side


def crop_with_padding(image: Image.Image, box: tuple[int, int, int, int], image_size: int) -> Image.Image:
    left, top, right, bottom = box
    canvas = Image.new("RGB", (right - left, bottom - top), (0, 0, 0))
    source_box = (max(0, left), max(0, top), min(image.width, right), min(image.height, bottom))
    if source_box[0] < source_box[2] and source_box[1] < source_box[3]:
        part = image.crop(source_box)
        canvas.paste(part, (source_box[0] - left, source_box[1] - top))
    return canvas.resize((image_size, image_size), Image.Resampling.BILINEAR)


def to_tensor(image: Image.Image, normalize: bool = True) -> torch.Tensor:
    # .copy() guarantees a writable array and avoids from_numpy read-only warnings.
    pixels = np.asarray(image, dtype=np.uint8).copy()
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD if normalize else tensor


def synchronized_augment(pre: torch.Tensor | None, post: torch.Tensor):
    """Same flips and 90-degree rotation, never a pre/post time swap.

    Uses PyTorch RNG; DataLoader generator/worker seeds control randomness.
    Photo jitter is deliberately excluded because independent photometric
    changes could masquerade as disaster damage.
    """
    h = bool(torch.rand(()) < 0.5)
    v = bool(torch.rand(()) < 0.5)
    k = int(torch.randint(0, 4, ()).item())

    def apply(x):
        if x is None:
            return None
        if h:
            x = torch.flip(x, dims=(-1,))
        if v:
            x = torch.flip(x, dims=(-2,))
        return torch.rot90(x, k, dims=(-2, -1)).contiguous()

    return apply(pre), apply(post)


class XBDBuildingDataset(Dataset):
    def __init__(
        self,
        root: Path | str,
        index_csv: Path | str,
        *,
        mode: str = "paired",
        augment: bool = False,
        image_size: int = 224,
        context_scale: float = 1.5,
        min_base: int = 32,
        normalize: bool = True,
    ):
        self.root = Path(root).expanduser().resolve()
        self.index_csv = Path(index_csv).expanduser().resolve()
        if mode not in {"paired", "post"}:
            raise ValueError("mode must be 'paired' or 'post'")
        if image_size < 16 or context_scale <= 0 or min_base < 1:
            raise ValueError("Invalid crop sizing parameters")
        if not self.index_csv.is_file():
            raise FileNotFoundError(self.index_csv)
        with self.index_csv.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            mandatory = {"protocol", "partition", "source_split", "scene_id", "disaster_event",
                         "building_index", "damage_label", "label_id", "x0", "y0", "x1", "y1"}
            if not mandatory.issubset(set(reader.fieldnames or [])):
                raise ValueError(f"Index missing columns: {sorted(mandatory - set(reader.fieldnames or []))}")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError("Empty building index")
        protocols = {r["protocol"] for r in self.rows}
        partitions = {r["partition"] for r in self.rows}
        if len(protocols) != 1 or len(partitions) != 1:
            raise ValueError("Mixed protocols or partitions in the same index")
        self.protocol = next(iter(protocols))
        self.partition = next(iter(partitions))
        if self.partition not in {"train", "val"}:
            raise ValueError("Refusing to access test/held-out data during development")
        if augment and self.partition != "train":
            raise ValueError("Augmentation is only permitted for the training partition")
        if any(r["source_split"] != "train" for r in self.rows):
            raise ValueError("Refusing an index that references the original test archive")
        if any(r["damage_label"] not in LABEL_TO_ID or
               int(r["label_id"]) != LABEL_TO_ID[r["damage_label"]] for r in self.rows):
            raise ValueError("Invalid label names or IDs in index")
        # Critical: never trust an arbitrary CSV simply because its metadata says train.
        frozen_scenes = load_frozen_scenes(self.root, self.protocol, self.partition)
        allowed = {r["scene_id"] for r in frozen_scenes}
        if any(r["scene_id"] not in allowed for r in self.rows):
            raise ValueError("Index includes a scene outside its frozen train/val split")
        self.train_dir = locate_training_assets(self.root)
        self.mode, self.augment = mode, augment
        self.image_size, self.context_scale, self.min_base = image_size, context_scale, min_base
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        scene = row["scene_id"]
        box = compute_crop_box(row, context_scale=self.context_scale, min_base=self.min_base)
        post_path = self.train_dir / "images" / f"{scene}_post_disaster.png"
        post_image = _read_rgb(str(post_path))
        post = to_tensor(crop_with_padding(post_image, box, self.image_size), self.normalize)
        pre = None
        if self.mode == "paired":
            pre_path = self.train_dir / "images" / f"{scene}_pre_disaster.png"
            pre_image = _read_rgb(str(pre_path))
            if pre_image.size != post_image.size:
                raise ValueError(f"Pre/post image dimensions differ in {scene}")
            pre = to_tensor(crop_with_padding(pre_image, box, self.image_size), self.normalize)
        if self.augment:
            pre, post = synchronized_augment(pre, post)
        result = {
            "label": torch.tensor(int(row["label_id"]), dtype=torch.long),
            "scene_id": scene,
            "building_index": int(row["building_index"]),
            "disaster_event": row["disaster_event"],
            "crop_xyxy": torch.tensor(box, dtype=torch.int32),
        }
        if self.mode == "paired":
            result.update(pre=pre, post=post)
        else:
            result["image"] = post
        return result


def make_loader(dataset: XBDBuildingDataset, *, batch_size: int = 8, num_workers: int = 0,
                seed: int = 42, shuffle: bool = False):
    if shuffle and dataset.partition != "train":
        raise ValueError("Do not shuffle validation samples")
    # Windows: using 0 workers for the initial correctness test avoids spawn issues;
    # later tune workers in a script guarded by if __name__ == '__main__'.
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
    )
