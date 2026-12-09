#!/usr/bin/env python3
"""Lossless post-disaster crop cache for DisasterVision ResNet V2.
Build: python train_xbd_cached.py build --root .
Verify: python train_xbd_cached.py verify --root .
Train: python train_xbd_cached.py train [original V2 arguments]
Only frozen train/validation indices are accepted by the original dataset.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import torch
from tqdm.auto import tqdm
import xbd_dataset as original

BaseDataset = original.XBDBuildingDataset
CACHE_ROOT = Path(os.environ.get('XBD_CROP_CACHE', '/tmp/disastervision_crops'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(ds):
    return dict(version=1, index_sha256=digest(ds.index_csv),
                preprocessing_sha256=digest(original.__file__),
                source_images=str((ds.train_dir / 'images').resolve()),
                protocol=ds.protocol, partition=ds.partition,
                image_size=ds.image_size, context_scale=ds.context_scale,
                min_base=ds.min_base, pillow_version=PIL.__version__,
                count=len(ds), mode='post')


def paths(ds):
    sig = signature(ds)
    key = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:20]
    return CACHE_ROOT / f'{ds.protocol}_{ds.partition}_{key}.npy', sig


def open_cache(ds):
    path, sig = paths(ds)
    meta = path.with_suffix('.json')
    if not path.is_file() or not meta.is_file():
        raise FileNotFoundError(f'No completed matching crop cache: {path}. Run build first.')
    if json.loads(meta.read_text()) != sig:
        raise ValueError(f'Cache metadata mismatch: {path}')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.dtype != np.uint8 or array.shape != (len(ds), ds.image_size, ds.image_size, 3):
        raise ValueError(f'Invalid cache shape or dtype: {path}')
    return array


def build_cache(ds):
    path, sig = paths(ds)
    meta = path.with_suffix('.json')
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    if path.exists() and meta.exists():
        array = open_cache(ds)
        print(f'Existing cache verified: {path} {array.shape}', flush=True)
        del array
        return
    temp = path.with_suffix('.partial.npy')
    temp.unlink(missing_ok=True)
    shape = (len(ds), ds.image_size, ds.image_size, 3)
    required = int(np.prod(shape))
    free = shutil.disk_usage(CACHE_ROOT).free
    if free < required + 2 * 1024**3:
        raise RuntimeError(f'Insufficient free disk: need {required/2**30:.2f} GiB plus 2 GiB margin')
    grouped = defaultdict(list)
    for i, row in enumerate(ds.rows):
        grouped[row['scene_id']].append((i, row))
    array = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=shape)
    try:
        for scene, rows in tqdm(grouped.items(), total=len(grouped), desc=f'Cache {ds.partition}'):
            # One decode per scene; write each crop at its original CSV row number.
            with Image.open(ds.train_dir / 'images' / f'{scene}_post_disaster.png') as source:
                image = source.convert('RGB')
                image.load()
            for i, row in rows:
                box = original.compute_crop_box(row, context_scale=ds.context_scale, min_base=ds.min_base)
                crop = original.crop_with_padding(image, box, ds.image_size)
                array[i] = np.asarray(crop, dtype=np.uint8)
        array.flush()
    finally:
        del array
    os.replace(temp, path)
    tmp_meta = meta.with_suffix('.json.tmp')
    tmp_meta.write_text(json.dumps(sig, indent=2) + '\n')
    os.replace(tmp_meta, meta)
    print(f'Cache ready: {ds.partition} | {len(ds):,} crops | {required/2**30:.2f} GiB', flush=True)


class CachedDataset(BaseDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mode != 'post':
            raise ValueError('This cache is post-disaster only; paired mode needs a separate cache.')
        self._cache = None
        # Fail immediately if the cache is absent or invalid.
        checked = open_cache(self)
        del checked

    def __getitem__(self, index):
        if self._cache is None:
            self._cache = open_cache(self)
        row = self.rows[index]
        box = original.compute_crop_box(row, context_scale=self.context_scale, min_base=self.min_base)
        post = original.to_tensor(Image.fromarray(self._cache[index]), self.normalize)
        if self.augment:
            _, post = original.synchronized_augment(None, post)
        return dict(image=post, label=torch.tensor(int(row['label_id']), dtype=torch.long),
                    scene_id=row['scene_id'], building_index=int(row['building_index']),
                    disaster_event=row['disaster_event'], crop_xyxy=torch.tensor(box, dtype=torch.int32))

    def __getstate__(self):
        # Workers independently open the mmap instead of serializing the array.
        state = self.__dict__.copy()
        state['_cache'] = None
        return state


def verify(ds, cached, n=64):
    rng = random.Random(42)
    indices = rng.sample(range(len(ds)), min(n, len(ds)))
    # Include all classes where available, plus boundary-touching crops.
    for label in range(4):
        candidate = next((i for i,r in enumerate(ds.rows) if int(r['label_id']) == label), None)
        if candidate is not None:
            indices.append(candidate)
    boundary = next((i for i,r in enumerate(ds.rows) if str(r.get('bbox_touches_edge')) == '1'), None)
    if boundary is not None:
        indices.append(boundary)
    for i in tqdm(sorted(set(indices)), desc=f'Equivalence {ds.partition} augment={ds.augment}'):
        seed = 1000 + i
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        a = ds[i]
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        b = cached[i]
        if a.keys() != b.keys():
            raise AssertionError('Sample keys differ')
        for k in a:
            equal = torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k]
            if not equal:
                raise AssertionError(f'Cache differs at {ds.partition} row {i}, field {k}')
    print(f'PASS: {ds.partition} | augment={ds.augment} | {len(set(indices))} identical samples', flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        import train_xbd_resnet_v2 as trainer
        trainer.XBDBuildingDataset = CachedDataset
        del sys.argv[1]
        trainer.main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'verify'])
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--protocol', choices=['cross', 'standard'], default='cross')
    parser.add_argument('--image-size', type=int, default=224)
    parser.add_argument('--context-scale', type=float, default=1.5)
    parser.add_argument('--min-base', type=int, default=32)
    args = parser.parse_args()
    root = args.root.resolve()
    for partition in ('train', 'val'):
        index = root / 'building_indices' / f'{args.protocol}_{partition}.csv'
        params = dict(mode='post', image_size=args.image_size, context_scale=args.context_scale, min_base=args.min_base)
        ds = BaseDataset(root, index, augment=False, **params)
        if args.action == 'build':
            build_cache(ds)
        else:
            verify(ds, CachedDataset(root, index, augment=False, **params))
            if partition == 'train':
                verify(BaseDataset(root, index, augment=True, **params),
                       CachedDataset(root, index, augment=True, **params), n=16)
    print('Completed:', args.action, flush=True)


if __name__ == '__main__':
    main()
