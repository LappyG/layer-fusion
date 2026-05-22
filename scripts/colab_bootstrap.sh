#!/usr/bin/env bash
# Colab bootstrap for the LWFF pilot.
#
# Expected to run in a Colab notebook cell as:
#   !bash scripts/colab_bootstrap.sh
# after the notebook has already:
#   1. Cloned the repo to /content/lwff
#   2. Mounted Google Drive at /content/drive
#
# What this script does (idempotent):
#   - Creates the Drive results folder if missing
#   - Symlinks /content/lwff/results → Drive (so run.json survives disconnects)
#   - Editable-installs the lwff package
#   - Quick sanity check that imports work + 9 models are registered
#   - Prints the GPU it actually got (Colab is random; warn if not A100)

set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/lwff}"
DRIVE_MOUNT="${DRIVE_MOUNT:-/content/drive/MyDrive}"
RESULTS_DIR="${RESULTS_DIR:-$DRIVE_MOUNT/lwff_results}"

cd "$REPO_DIR"

# 1. Drive-backed results dir
if [ ! -d "$DRIVE_MOUNT" ]; then
  echo "FAIL: $DRIVE_MOUNT is not mounted. Run drive.mount('/content/drive') first."
  exit 1
fi
mkdir -p "$RESULTS_DIR"

# 2. Symlink results/ → Drive (so each run.json is persisted as it's written)
if [ -L results ]; then
  rm results
elif [ -d results ]; then
  echo "WARN: local results/ directory exists; preserving as results.local-backup/"
  mv results results.local-backup
fi
ln -s "$RESULTS_DIR" results
echo "[bootstrap] results/ -> $RESULTS_DIR"
echo "[bootstrap] existing run records in Drive: $(find results -name 'run.json' 2>/dev/null | wc -l)"

# 3. Editable install (idempotent)
pip install -q -e . >/dev/null
pip install -q pyyaml >/dev/null
echo "[bootstrap] lwff installed editable"

# 4. Sanity check
python - <<'PY'
import torch
from lwff.models import MODEL_REGISTRY
print(f"[bootstrap] torch={torch.__version__} cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    print(f"[bootstrap] GPU={name}")
    if "A100" not in name:
        print(f"[bootstrap] WARNING: this is not an A100. Pilot timings assume A100; expect slower.")
assert len(MODEL_REGISTRY) == 9, f"expected 9 models, got {sorted(MODEL_REGISTRY)}"
print(f"[bootstrap] {len(MODEL_REGISTRY)} models registered: {sorted(MODEL_REGISTRY)}")
PY

# 5. Verify the no-simulation guard still passes (regression check on the cloned repo)
make verify-no-simulation
echo "[bootstrap] ready to run: python experiments/run_pilot.py --matrix configs/sweep/pilot.yaml"
