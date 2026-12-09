#!/usr/bin/env python3
"""Index labeled xBD buildings from a frozen TRAIN or VALIDATION scene partition.

Never reads final-test or held-out-test splits. Never moves/modifies source files.
Run from the folder containing splits/ and train_images_labels_targets/:
 python build_xbd_building_index.py --root . --protocol cross --partition train --max-scenes 12
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from shapely import wkt

LABEL_TO_ID = {
    "no-damage": 0,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}

FIELDS = (
    "protocol", "partition", "source_split", "scene_id", "disaster_event",
    "building_index", "damage_label", "label_id",
    "x0", "y0", "x1", "y1", "polygon_area_px2", "bbox_touches_edge",
)


def locate_training_assets(root: Path) -> Path:
    parent = root / "train_images_labels_targets"
    if not parent.is_dir():
        raise FileNotFoundError(f"Missing extracted training dataset: {parent}")
    candidates = sorted({p.parent for p in parent.rglob("images")
                         if p.is_dir() and (p.parent / "labels").is_dir()})
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one train images/labels pair, found: {candidates}")
    return candidates[0]


def load_frozen_scenes(root: Path, protocol: str, partition: str) -> list[dict]:
    if protocol not in {"standard", "cross"} or partition not in {"train", "val"}:
        raise ValueError("Only 'standard'/'cross' protocols and 'train'/'val' partitions are allowed")
    path = root / "splits" / f"{protocol}_{partition}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen split: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        expected = {"scene_id", "disaster_event", "split"}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Frozen split CSV must contain {sorted(expected)}")
        scenes = list(reader)
    if not scenes:
        raise ValueError(f"Empty frozen split: {path}")
    if any(row["split"] != "train" for row in scenes):
        raise ValueError("Safety check failed: split includes original TEST scenes")
    if len({r["scene_id"] for r in scenes}) != len(scenes):
        raise ValueError("Duplicate scene IDs in split CSV")
    if protocol == "cross":
        report_path = root / "splits" / "split_report.json"
        if not report_path.is_file():
            raise ValueError("Cross-event split report missing; cannot verify event holdout")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        heldout = report.get("cross_event_heldout")
        if not heldout:
            raise ValueError("Missing cross_event_heldout in split report")
        if any(s["disaster_event"] == heldout for s in scenes):
            raise ValueError(f"Cross-event leakage: held-out {heldout!r} found in {partition}!")
    return sorted(scenes, key=lambda r: r["scene_id"])


def normalize_label(value: str) -> str:
    return str(value or "").strip().lower().replace("_", "-").replace(" ", "-")


def build_index(
    root: Path,
    protocol: str = "cross",
    partition: str = "train",
    *,
    max_scenes: int | None = None,
    min_bbox: float = 3.0,
    image_size: int = 1024,
    output: Path | None = None,
) -> tuple[Path, dict]:
    root = root.expanduser().resolve()
    scenes = load_frozen_scenes(root, protocol, partition)
    train_dir = locate_training_assets(root)
    if max_scenes is not None:
        if max_scenes < 1:
            raise ValueError("max_scenes must be positive")
        scenes = scenes[:max_scenes]
    if min_bbox < 0 or image_size < 1:
        raise ValueError("min_bbox and image_size must be valid")
    postfix = f"_pilot{max_scenes}" if max_scenes else ""
    output = (output or root / "building_indices" / f"{protocol}_{partition}{postfix}.csv").resolve()
    report_path = output.with_suffix(".summary.json")
    if output.exists() or report_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing index/report: {output}")

    counts = Counter()
    skipped = Counter()
    indexed: list[dict] = []
    for row in scenes:
        scene = row["scene_id"]
        pre_img = train_dir / "images" / f"{scene}_pre_disaster.png"
        post_img = train_dir / "images" / f"{scene}_post_disaster.png"
        label_path = train_dir / "labels" / f"{scene}_post_disaster.json"
        for path in (pre_img, post_img, label_path):
            if not path.is_file():
                raise FileNotFoundError(f"Training asset missing: {path}")
        document = json.loads(label_path.read_text(encoding="utf-8"))
        features = document.get("features", {}).get("xy")
        if not isinstance(features, list):
            raise ValueError(f"features.xy is not a list: {label_path}")
        for i, feature in enumerate(features):
            if not isinstance(feature, dict):
                skipped["malformed_feature"] += 1
                continue
            props = feature.get("properties") or {}
            if not isinstance(props, dict) or str(props.get("feature_type", "building")).lower() != "building":
                skipped["not_building"] += 1
                continue
            label = normalize_label(props.get("subtype"))
            if label not in LABEL_TO_ID:
                skipped["unclassified_or_unknown"] += 1
                continue
            try:
                geometry = wkt.loads(feature.get("wkt") or "")
                if geometry.is_empty or not geometry.is_valid or geometry.geom_type not in ("Polygon", "MultiPolygon"):
                    skipped["invalid_geometry"] += 1
                    continue
                x0, y0, x1, y1 = geometry.bounds
                width, height = x1 - x0, y1 - y0
                if not all(math.isfinite(v) for v in (x0, y0, x1, y1, geometry.area)) or geometry.area <= 0:
                    skipped["invalid_geometry"] += 1
                    continue
                if min(width, height) < min_bbox:
                    skipped["too_small"] += 1
                    continue
                if x1 <= 0 or y1 <= 0 or x0 >= image_size or y0 >= image_size:
                    skipped["outside_image"] += 1
                    continue
            except Exception:
                skipped["invalid_geometry"] += 1
                continue
            touches_edge = int(x0 < 0 or y0 < 0 or x1 > image_size or y1 > image_size)
            indexed.append({
                "protocol": protocol, "partition": partition, "source_split": "train",
                "scene_id": scene, "disaster_event": row["disaster_event"],
                "building_index": i, "damage_label": label, "label_id": LABEL_TO_ID[label],
                "x0": f"{x0:.5f}", "y0": f"{y0:.5f}",
                "x1": f"{x1:.5f}", "y1": f"{y1:.5f}",
                "polygon_area_px2": f"{geometry.area:.5f}", "bbox_touches_edge": touches_edge,
            })
            counts[label] += 1
    if not indexed:
        raise ValueError("No labeled buildings found: inspect the label JSONs and min_bbox")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(indexed)
    report = {
        "source": "xBD post-disaster polygons within frozen TRAIN or VALIDATION scenes",
        "protocol": protocol, "partition": partition, "pilot_scene_limit": max_scenes,
        "scenes_indexed": len(scenes), "buildings_indexed": len(indexed),
        "label_counts": {key: counts[key] for key in LABEL_TO_ID},
        "skipped_features": dict(skipped), "min_bbox_pixels": min_bbox,
        "assumed_image_size_px": image_size,
        "source_split_csv": str(root / "splits" / f"{protocol}_{partition}.csv"),
        "notes": [
            "This index stores bounding boxes only, not copies of the satellite images.",
            "Building labels come from post-disaster XY polygon annotations.",
            "The same post-disaster bounding box will be applied to pre and post images.",
            "Original test and event-held-out partitions were not read.",
            "Building-level class counts may differ from audit counts due to geometry filters.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return output, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training/validation-only xBD building index")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--protocol", choices=("standard", "cross"), default="cross")
    parser.add_argument("--partition", choices=("train", "val"), default="train")
    parser.add_argument("--max-scenes", type=int, default=None,
                        help="Pilot only: index the first N frozen training scenes")
    parser.add_argument("--min-bbox", type=float, default=3.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        path, report = build_index(args.root, args.protocol, args.partition,
                                   max_scenes=args.max_scenes, min_bbox=args.min_bbox,
                                   output=args.output)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        raise SystemExit(f"Indexing failed: {exc}") from exc
    print(f"Saved index: {path}")
    print(f"Scenes: {report['scenes_indexed']:,} | labeled buildings: {report['buildings_indexed']:,}")
    print("Damage labels:", report["label_counts"])
    print("Skipped:", report["skipped_features"])
    print("Only authorized train/val JSON labels were indexed; no image pixels were opened.")


if __name__ == "__main__":
    main()
