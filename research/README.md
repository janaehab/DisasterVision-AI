# Research source and aggregate results

This source collection includes the trainers for E01–E10, the post- and pre-disaster crop cache utilities, dataset preprocessing, building indexing, the frozen-model E11 evaluation and offline Grad-CAM. The `results/` directory contains aggregate E11 metrics for all six evaluated checkpoints. The scripts preserve the research implementation rather than replacing it with a new training pipeline.

## Experiment map

| Experiment | Script | Purpose |
| --- | --- | --- |
| E01 | `train_xbd_cached.py` + `train_xbd_resnet_v2.py` | Post-disaster ResNet baseline |
| E02 | `train_xbd_early_fusion.py` | Six-channel early fusion and paired crop cache |
| E03 | `train_xbd_siamese.py` | Shared encoder with deep temporal fusion |
| E04 | `train_xbd_multiscale.py` | Multi-scale temporal fusion (deployed architecture) |
| E05 | `train_xbd_attention.py` | Attention-guided change pooling |
| E06A/B | `train_xbd_weighted.py`, `train_xbd_focal.py` | Weighted cross-entropy and focal loss |
| E07 | `train_xbd_ordinal.py` | Ordinal-aware loss |
| E08A/B | `train_xbd_regularized.py` | Dropout and weight-decay experiments |
| E09A/B | `train_xbd_ablation.py` | Shallow temporal fusion ablations |
| E10 | `train_xbd_multiseed.py` | Repeated-seed E03/E04 comparison |
| E11 | `evaluate_xbd_e11.py` | Validation reproduction gate and frozen final evaluation |
| Explainability | `gradcam_xbd_e11.py` | Branch/stage Grad-CAM on saved predictions |

## Reproduction prerequisites

This is a research source release, not a self-contained reproduction bundle. Obtain authorized xBD data, the original frozen split definitions and building indices, experiment configurations and checkpoints separately. The original scripts require the matching dataset directory layout. E11 also requires the scene audit, checkpoint metadata and validation gate workflow; the Grad-CAM script additionally requires the saved per-building predictions and indices. The final reported scores cannot be reproduced from the aggregate metrics alone.

Python dependencies for these modules include PyTorch, torchvision, NumPy, Pillow, Shapely, tqdm and Matplotlib. Use compatible versions and the original experiment configurations, not the CLI defaults, to reproduce the reported runs. Full training and E11 validation parity require the appropriate GPU environment. Several trainers require an existing dedicated private Kaggle backup dataset and locally configured Kaggle credentials; never commit credentials or point checkpoint uploads at a public dataset. Original script paths and backup behavior are preserved.

The cached baseline uses `train_xbd_cached.py build` and `verify` before training. Paired training uses the corresponding `train_xbd_early_fusion.py build` and `verify` steps after the matching post cache is built. Configure the cache directory with `XBD_CROP_CACHE` where needed. These are workflow descriptions, not instructions to rerun the completed experiments. Never tune on the final evaluation partitions.

## Evaluation and distribution policy

The E11 `test` partition is the test archive in the xBD mirror used for this study; `heldout` is the separate Hurricane Michael event-held-out partition. No raw xBD imagery, per-building annotations/predictions, weights or image-derived heatmaps are distributed here. The public application uses synthetic demonstration images pending confirmation of redistribution rights. Synthetic inputs demonstrate functionality, not benchmark accuracy. Hosted inference and derived-weight permissions require separate review.
