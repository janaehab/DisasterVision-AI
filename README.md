# DisasterVision AI

**Multi-temporal satellite damage classification · Explainable AI · Cloud-hosted research prototype**

[Launch the live application](https://disastervision-ai-xjowydt4wq-uc.a.run.app)

DisasterVision AI estimates building-level damage severity from paired, aligned pre- and post-disaster satellite images. The project combines a custom multi-scale Siamese ResNet18, a controlled experimental study on xBD, interactive Grad-CAM explanations, and a containerized web application hosted on Google Cloud Run.

> **Research prototype only.** Not for operational emergency decisions. The model generalizes poorly to unseen disasters, and high softmax scores can be wrong. Human verification is required.

## Why this project?

Satellite imagery can support humanitarian damage assessment, but high performance on familiar events does not guarantee reliability on a new disaster. This project investigates whether multi-scale temporal fusion improves building classification and evaluates its limitations under event-level distribution shift.

## Try the application

1. Open the [live demo](https://disastervision-ai-xjowydt4wq-uc.a.run.app). The service may have a cold start after inactivity.
2. Load the synthetic demo or upload your own permitted, aligned 1024 × 1024 pre/post images.
3. Draw building bounding boxes or import a JSON list of locations; run assessment.
4. Select a building to inspect four uncalibrated class scores and generate multi-scale Grad-CAM.
5. Switch between before/after views, use the comparison slider, zoom and pan, and export JSON results. For local annotated examples, the dashboard can compare predictions with supplied ground truth.

**Dataset and demo policy:** The public demonstration uses synthetic imagery because redistribution permissions for the original xBD imagery and annotations have not been fully confirmed. The synthetic examples demonstrate application functionality, not model accuracy. All reported benchmark results were obtained from real xBD imagery. Real scenes and image-derived visualizations are kept out of the public documentation and bundled demo pending permission review. The hosted model is not offered as a downloadable checkpoint; permission for hosted inference and redistribution of derived weights must be confirmed separately.

The four labels are no damage, minor damage, major damage, and destroyed. Locations must be supplied: this is not an automatic building detector, image registration system, or segmentation model.

## Research design

- xBD paired imagery, using the Kaggle mirror `qianlanzz/xbd-dataset`.
- 112,108 training buildings and 25,181 validation buildings, partitioned by scene; Hurricane Michael excluded from development.
- 53,822 xBD mirror test buildings and 22,432 separate Hurricane Michael held-out buildings.
- 16 training runs: 12 seed-42 configurations, followed by four additional E03/E04 runs with seeds 123 and 2026.
- Primary metric: four-class macro-F1. E04 seed 42 selected using validation only, before final testing. Six checkpoint validation results reproduced exactly in E11.

## Model architecture

A shared ImageNet-initialized ResNet18 processes the two 224 × 224 building crops. The deepest stage contributes pooled post-disaster features and their absolute pre/post difference. Earlier stages contribute pooled post features and pooled spatial absolute differences. Concatenation gives a 1,920-dimensional representation, mapped by a linear head to four logits. The selected network has 11,184,196 trainable parameters.

```mermaid
flowchart LR
    A[Aligned pre image] --> C[Building crop and normalization]
    B[Aligned post image] --> C
    C --> D[Shared ResNet18 encoder]
    D --> E[Four-stage post and absolute-difference fusion]
    E --> F[1920 features]
    F --> G[Four damage logits]
    D --> H[Pre and post Grad-CAM]
```

## Results

**Frozen deployment checkpoint: E04, seed 42.** Metrics below are from the archived E11 real-image evaluation; the xBD mirror test partition contains multiple events including separate Hurricane Michael scenes.

| Metric | Validation | xBD mirror test | Hurricane Michael |
| --- | --- | --- | --- |
| Macro-F1 | 79.30% | 74.37% | 31.46% |
| Accuracy | 90.76% | 88.74% | 64.27% |
| Balanced accuracy | 77.48% | 72.03% | 32.75% |
| Ordinal MAE | 0.146 | 0.167 | 0.498 |
| Severe error rate | 4.05% | 4.27% | 11.37% |
| Expected calibration error | 1.22% | 3.06% | 18.81% |

**Three-seed macro-F1 (%; mean ± sample SD):**

| Architecture | Validation | xBD mirror test | Hurricane Michael |
| --- | --- | --- | --- |
| E03 | 76.23 ± 2.17 | 72.95 ± 0.76 | 31.09 ± 0.53 |
| E04 | 77.02 ± 2.34 | 73.45 ± 0.82 | 31.64 ± 0.20 |

The multi-scale variant improves the mean macro-F1 modestly over the deep-only Siamese baseline on all three partitions; three seeds do not establish statistical significance. The model's held-out accuracy is lower than an always-no-damage baseline (64.94%). Its macro-F1 and balanced accuracy exceed that baseline, but are inadequate for operational use.

### Failure analysis

| Class recall | Validation | xBD mirror test | Hurricane Michael |
| --- | --- | --- | --- |
| No damage | 97.07% | 96.69% | 95.31% |
| Minor damage | 58.03% | 44.25% | 5.09% |
| Major damage | 73.39% | 67.11% | 3.10% |
| Destroyed | 81.43% | 80.05% | 27.51% |

On Hurricane Michael, 6,886 of 7,864 damaged buildings were classified as undamaged (87.56%). There were 2,550 errors spanning at least two damage levels, of which 648 had scores of at least 90%. Expected calibration error (15 equal-width confidence bins) rose from 1.22% on validation to 18.81% on the unseen event. A 90% score threshold still yielded only 76.14% accuracy on retained held-out predictions (52.12% coverage).

These findings motivate further research on domain generalization, uncertainty estimation and robust temporal representations. The observed degradation is consistent with distribution shift; its specific causes have not been established. No further tuning was performed on the final evaluation sets.

## Explainability

Grad-CAM is generated for both temporal branches at each of the four encoder stages, targeting the selected class logit. Paired maps share a normalization scale within a stage; intensities are not directly comparable across stages or examples. The offline study includes 21 deliberately selected cases (correct predictions and missed damage), with 168 branch-stage heatmaps. All 21 FP32 predicted classes matched their saved mixed-precision decisions. Attribution maps are qualitative, not causal explanations or pixel-level damage masks.

## System architecture

```mermaid
flowchart LR
    U[Browser] --> N[React and Nginx]
    N -->|Same origin API| F[FastAPI]
    F --> P[Crop and normalize]
    P --> M[PyTorch E04 CPU]
    M --> R[Predictions and Grad-CAM]
    R --> N
```

**Stack:** Python, PyTorch, torchvision, FastAPI, React, TypeScript, Vite, CSS, Nginx, Docker Compose, Google Cloud Run, Artifact Registry, pytest.

The Cloud Run service runs a frontend ingress container and a CPU inference sidecar, with request-based scaling and zero minimum instances. The checkpoint is embedded in a private registry image. Local Compose mounts it read-only. The app was tested locally, in Docker and via the authenticated cloud proxy before public launch. Public access has no dedicated rate limiter; monitor usage and costs.

## Local setup

The following assumes the project source and an authorized copy of the frozen E04 checkpoint are available. **Weights, original dataset images, local data folders and evaluation archives are not intended for public distribution.** Without permitted weights, local inference cannot run.

```powershell
# From the project root, with Docker Desktop running
# Place the verified E04 checkpoint at:
# disastervision_backend/model/best_model.pt
# If package-lock.json is missing, generate it in disastervision_frontend
# using npm install --package-lock-only before building
docker compose up --build --wait
```

Open `http://127.0.0.1:8080`. To stop: `docker compose down`.

If you already have the authorized E11 evaluation archive, the backend's `scripts/import_checkpoint.py` imports and verifies the selected checkpoint. Expected SHA-256: `56f453ac9c4de3aecf86f5ac99955c0afcc7d42cac2af35e07eba6234c8712ee`.

```powershell
docker compose exec backend python -m pytest -q -p no:cacheprovider
# With the backend's local Python environment available:
.\disastervision_backend\.venv\Scripts\python.exe .\scripts\docker_smoke_test.py
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Model readiness |
| GET | `/api/model` | Model card and evaluation information |
| POST | `/api/predict` | Classify supplied bounding boxes |
| POST | `/api/explain` | Generate live pre/post Grad-CAM |

The frontend proxy adds `/api`; direct FastAPI paths omit that prefix. Inputs are single-frame aligned 1024 × 1024 PNG/JPEG pairs with up to 128 valid boxes (top-left origin, x right, y down). Prediction responses contain class IDs, labels, bounding boxes, crop bounds, four class scores and counts. Scores are not calibrated.

## Research artifacts

- [Research and engineering report](docs/DisasterVision_Research_Report.docx)
- [Research source and aggregate E11 results](research/README.md)

The research source includes the E01–E10 trainers, cache utilities, E11 evaluation and Grad-CAM. Authorized data, frozen split/index files, original experiment configurations and checkpoints must be supplied separately for full reproduction.

## Repository layout

```text
disastervision_backend/    # API, preprocessing, model, tests, checkpoint importer
disastervision_frontend/   # React interface and synthetic demo
cloud_run/                 # Cloud image preparation and service configuration
scripts/                   # Docker HTTP smoke test
research/                  # Available experiment source and aggregate metrics
docs/                      # Research report
compose.yaml              # Local deployment
```

## Limitations and future work

- Strong class imbalance and severe degradation on an unseen event; image-level alignment and input footprints are assumed.
- Scene-disjoint splits do not rule out neighboring geographic overlap; only one event was fully held out, and the mirror's byte identity with the original release is not established.
- Confidence is uncalibrated, and qualitative examples are intentionally selected rather than random.
- Future work: event-grouped cross-validation, geographic separation, robust training, calibrated uncertainty and independent evaluation on a new untouched disaster. No claim of operational readiness or state-of-the-art performance.
- Access and costs depend on the cloud service remaining funded. Dataset and derived-weight terms need review before any additional release. No license for third-party imagery or weights is granted by this README.

## References and acknowledgments

- Gupta et al. (2019). [xBD: A Dataset for Assessing Building Damage from Satellite Imagery](https://arxiv.org/abs/1911.09296).
- He et al. (2016). [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/CVPR.2016.90).
- Selvaraju et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://doi.org/10.1109/ICCV.2017.74).

The xBD authors and imagery providers retain their respective rights. The benchmark numbers above are this project's experimental results, not published xBD leaderboard scores.
