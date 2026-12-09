# DisasterVision — Phase 4 local containers

Apply this ZIP to the existing Phase 3 project root, alongside `disastervision_backend` and `disastervision_frontend`. No Python/React source files are replaced. Docker Desktop must be running in Linux-container mode. Existing verified E04 checkpoint and the npm lockfile from your working frontend are required. This package is for local use, not public deployment.

## PowerShell (project root)

```powershell
cd "$env:USERPROFILE\Downloads\DisasterVision"
docker info --format '{{.OSType}}'
Test-Path .\disastervision_backend\model\best_model.pt
Test-Path .\disastervision_frontend\package-lock.json
```

Expected: `linux`, `True`, `True`. If the lockfile is missing, run `npm.cmd install --package-lock-only` inside the frontend folder and return to the root. Do not regenerate an existing working lockfile. The checkpoint is mounted read-only and reverified by the existing API at startup. The model is not part of either build context or image.

```powershell
docker compose config --quiet
docker compose up --build --wait
docker compose ps
Invoke-RestMethod http://127.0.0.1:8080/api/health
```

Open http://127.0.0.1:8080. Backend port 8000 is internal; use the same-origin `/api/` routes at 8080. Test synthetic demo and local real imagery (do not add imagery to the source tree). Run:

```powershell
docker compose exec backend python -m pytest -q -p no:cacheprovider
.\disastervision_backend\.venv\Scripts\python.exe .\scripts\docker_smoke_test.py
```

The smoke script checks static demo assets, readiness, live prediction consistency against the previous Windows smoke test, live explanations and invalid request rejection. Real-scene and browser tests remain manual. No new dependencies are required on Windows if the existing venv is present. For errors: `docker compose logs --tail 100 backend frontend`. Stop with `docker compose down`. Launch again with `docker compose up --wait`. To rebuild after source changes: `docker compose up --build --wait`.

## Implementation and limitations

Python 3.13 CPU PyTorch, Node 22 build stage, Nginx static frontend and same-origin API reverse proxy; no Vite dev server in runtime. A single Uvicorn worker preserves the existing model lock. Local host binding, 25 MiB HTTP body cap, bounded request timeouts, and existing API validation. Not a complete public security design: no TLS, authentication, abuse protection or production monitoring. Image tags and Python transitive dependencies are not digest-locked; npm uses your existing lockfile. Actual Docker build/runtime verification must be done on a Docker host; no Docker daemon is available in the packaging environment. Do not publish container images or trained weights until licensing is checked. xBD imagery and other local assets are excluded from the allowlisted build contexts; the bundled synthetic demo is the original Phase 2 demo. Local example import remains unchanged. No model retraining or preprocessing changes.
