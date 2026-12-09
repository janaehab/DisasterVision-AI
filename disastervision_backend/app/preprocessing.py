"""Original xBD crop and tensor helpers, copied from the supplied xbd_dataset.py."""
import math
import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).reshape(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).reshape(3, 1, 1)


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


