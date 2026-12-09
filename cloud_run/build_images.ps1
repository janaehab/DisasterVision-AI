$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "Docker command failed ($LASTEXITCODE). Stop and inspect the output." }
}
$weights = Join-Path $root 'disastervision_backend\model\best_model.pt'
if (!(Test-Path -LiteralPath $weights -PathType Leaf)) { throw 'Original model checkpoint not found.' }
$actual = (Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne '56f453ac9c4de3aecf86f5ac99955c0afcc7d42cac2af35e07eba6234c8712ee') { throw 'Checkpoint SHA-256 mismatch. Do not build.' }
Write-Host 'PASS: original E04 checkpoint verified'
foreach ($image in @('disastervision-backend:latest','disastervision-frontend:latest')) {
    $platform = & docker image inspect --format '{{.Os}}/{{.Architecture}}' $image
    if ($LASTEXITCODE -ne 0 -or $platform -ne 'linux/amd64') { throw "Missing or incompatible local image: $image" }
}
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ('dv-cloud-' + [Guid]::NewGuid().ToString('N'))
try {
    $backend = Join-Path $stage 'backend'
    $frontend = Join-Path $stage 'frontend'
    New-Item -ItemType Directory -Path $backend,$frontend -Force | Out-Null
    Copy-Item -LiteralPath $weights -Destination (Join-Path $backend 'best_model.pt')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Dockerfile.backend') -Destination (Join-Path $backend 'Dockerfile')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Dockerfile.frontend') -Destination (Join-Path $frontend 'Dockerfile')
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'nginx.cloud.conf') -Destination (Join-Path $frontend 'nginx.conf')
    Invoke-Docker build --pull=false -t disastervision-backend:cloud-v1 $backend
    Invoke-Docker build --pull=false -t disastervision-frontend:cloud-v1 $frontend
    Invoke-Docker run --rm --entrypoint python disastervision-backend:cloud-v1 -c "import hashlib; from pathlib import Path; p=Path('/app/model/best_model.pt'); assert hashlib.sha256(p.read_bytes()).hexdigest()=='56f453ac9c4de3aecf86f5ac99955c0afcc7d42cac2af35e07eba6234c8712ee'; print('PASS: embedded checkpoint verified')"
    Invoke-Docker run --rm --entrypoint nginx disastervision-frontend:cloud-v1 -t
    Write-Host 'CLOUD IMAGES PREPARED AND LOCAL CHECKS PASSED'
    Invoke-Docker image ls --filter 'reference=disastervision-*:cloud-v1'
} finally {
    if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
}
