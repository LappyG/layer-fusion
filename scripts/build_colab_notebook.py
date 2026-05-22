"""Build a self-contained Colab notebook from the lwff repo.

Bundles every source file the pilot needs into a single .ipynb that the user
can upload directly to Colab — no GitHub clone, no PAT, no zip-and-extract.
The notebook's first code cell rebuilds the file tree on the Colab filesystem
from a JSON-embedded dict, then installs and runs the pilot in-process.

Regenerate after any source change:

    make colab-notebook

The output is written to ./Layer_Fusion_Pilot.ipynb at the repo root.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "Layer_Fusion_Pilot.ipynb"

# Patterns relative to REPO_ROOT. Order is informational only — the file map
# is unordered when reconstructed.
BUNDLE_PATTERNS = [
    "pyproject.toml",
    "Makefile",
    "src/lwff/__init__.py",
    "src/lwff/models/*.py",
    "src/lwff/data/*.py",
    "src/lwff/train/*.py",
    "src/lwff/eval/*.py",
    "src/lwff/stats/*.py",
    "experiments/run_train.py",
    "experiments/run_pilot.py",
    "experiments/aggregate.py",
    "configs/base.yaml",
    "configs/glue/*.yaml",
    "configs/model/*.yaml",
    "configs/sweep/pilot.yaml",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def collect_bundle() -> dict[str, str]:
    files: dict[str, str] = {}
    for pattern in BUNDLE_PATTERNS:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(REPO_ROOT)
            files[str(rel)] = path.read_text()
    return files


def _cell(cell_type: str, source: str) -> dict:
    cell = {
        "cell_type": cell_type,
        "id": str(uuid.uuid4()),
        "metadata": {},
        "source": [line + "\n" for line in source.rstrip("\n").split("\n")],
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def build_notebook(files: dict[str, str], git_sha: str) -> dict:
    cells = []

    cells.append(_cell("markdown", f"""\
# Layer-Wise Feature Fusion — Pilot on Colab A100

**Single-file driver.** This notebook bundles the entire `lwff` package; no GitHub clone or repo upload needed. Built from commit `{git_sha[:12]}`.

## What this pilot answers

Three numbers that decide whether to spend more compute beyond this 12-hour Colab session:

1. **CKA(L/3, L) for the pure CP-Triadic model on SST-2** — target ≥ 0.90 (the collapse conjecture)
2. **CKA(L/3, L) for the Residual Highway model on SST-2** — target < 0.85 (the fix works)
3. **Residual Highway accuracy − Linear Concat accuracy on SST-2** — target > 0, paired-bootstrap p < 0.01

If all three pass, scale up (RoBERTa-large, MNLI, QNLI, hyperparameter sweep). If any fail, **do not spend more compute** — re-read `paper/LIMITATIONS.md` and reframe the paper.

## Pilot matrix

- 9 models × 3 datasets (SST-2, MRPC, RTE) × 3 seeds = 81 runs
- RoBERTa-base backbone
- Expected wall-clock: 7–8 hours on A100

## Survives Colab disconnects

Every `run.json` is written to **Google Drive** as it's produced. If the session dies (12-hour hard limit, idle timeout, GPU revocation), re-open the notebook and re-run all cells — the pilot sequencer skips cells that already have a record and resumes from where it stopped.

## Before you run

1. Runtime → Change runtime type → **A100 GPU**.
2. Make sure the **60 compute credits** (≈12 A100-hours) are available.
3. Run the cells in order.
"""))

    # Code cell 1: Drive mount
    cells.append(_cell("code", """\
# Mount Google Drive so run.json files persist across Colab disconnects.
from google.colab import drive
drive.mount('/content/drive')
"""))

    # Code cell 2: unpack the bundle
    files_json = json.dumps(files, indent=1, ensure_ascii=False, sort_keys=True)
    cells.append(_cell("code", f"""\
# Unpack the lwff package onto Colab's filesystem.
# All file contents are JSON-embedded below. To re-generate this notebook after
# a source change in the repo, run `make colab-notebook` locally.
import json, pathlib, os

LWFF_GIT_SHA = {git_sha!r}
LWFF_BUNDLE = json.loads(r\"\"\"
{files_json}
\"\"\")

os.chdir('/content')
target = pathlib.Path('/content/lwff')
target.mkdir(parents=True, exist_ok=True)
os.chdir(target)
for rel, content in LWFF_BUNDLE.items():
    p = pathlib.Path(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
print(f'wrote {{len(LWFF_BUNDLE)}} files into {{target}} (source commit: {{LWFF_GIT_SHA[:12]}})')
"""))

    # Code cell 3: install + persistent results symlink + sanity
    cells.append(_cell("code", """\
# 1. Init a git repo so run_train.py records a real, traceable commit SHA.
# 2. Symlink results/ → Google Drive so JSONs survive disconnects.
# 3. Editable-install the lwff package.
# 4. Sanity check: 9 models registered, no-simulation guard passes, GPU is A100.
import os, pathlib, subprocess, sys
os.chdir('/content/lwff')

# Create git repo from the unpacked bundle so every run.json has a real SHA.
_git_dir = pathlib.Path('/content/lwff/.git')
if not _git_dir.exists():
    subprocess.check_call(['git', 'init', '-q'], cwd='/content/lwff')
    subprocess.check_call(['git', 'config', 'user.email', 'colab@lwff.local'], cwd='/content/lwff')
    subprocess.check_call(['git', 'config', 'user.name', 'Colab runner'], cwd='/content/lwff')
    subprocess.check_call(['git', 'add', '-A'], cwd='/content/lwff')
    subprocess.check_call(
        ['git', 'commit', '-m', f'colab bundle {LWFF_GIT_SHA[:12]}', '-q'],
        cwd='/content/lwff',
    )
_sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd='/content/lwff', text=True).strip()
print(f'git SHA: {_sha[:12]}  (bundle built from: {LWFF_GIT_SHA[:12]})')

RESULTS_DIR = pathlib.Path('/content/drive/MyDrive/lwff_results')
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

local_results = pathlib.Path('/content/lwff/results')
if local_results.is_symlink():
    local_results.unlink()
elif local_results.exists():
    local_results.rename('/content/lwff/results.local-backup')
local_results.symlink_to(RESULTS_DIR)
print(f'results/ -> {RESULTS_DIR}')
existing = list(RESULTS_DIR.rglob('run.json'))
print(f'existing run records in Drive: {len(existing)}')

subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', '.'])
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pyyaml'])

import torch
print(f'torch={torch.__version__}  cuda={torch.cuda.is_available()}')
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    print(f'GPU: {name}')
    if 'A100' not in name:
        print('WARNING: this is NOT an A100. Pilot timings assume A100; expect slower runs.')

sys.path.insert(0, '/content/lwff/src')
from lwff.models import MODEL_REGISTRY
assert len(MODEL_REGISTRY) == 9, f'expected 9 models, got {sorted(MODEL_REGISTRY)}'
print(f'{len(MODEL_REGISTRY)} models registered: {sorted(MODEL_REGISTRY)}')

# Regression guard: must not contain active uses of FAST_DRY_RUN code.
guard = subprocess.run(['make', 'verify-no-simulation'], capture_output=True, text=True)
print(guard.stdout.strip())
assert guard.returncode == 0, 'no-simulation guard FAILED — refuse to proceed.'
"""))

    # Code cell 4: optional smoke
    cells.append(_cell("markdown", """\
## (Optional) Smoke test before burning A100 hours

Runs the slowest model (`residual_highway`) on 100 SST-2 examples for 1 epoch. ~3–5 minutes on A100. If this fails, fix it before running the full pilot.
"""))
    cells.append(_cell("code", """\
import subprocess, sys
subprocess.run(
    [sys.executable, 'experiments/run_train.py',
     '--model', 'residual_highway', '--dataset', 'sst2', '--smoke'],
    cwd='/content/lwff',
    check=True,
)
"""))

    # Code cell 5: pilot sequencer
    cells.append(_cell("markdown", """\
## Run the 81-cell pilot

Streams output to the cell, which keeps Colab from idle-timing-out. If the session dies mid-pilot, re-open this notebook and re-run all cells — the sequencer will skip every cell that already has a `run.json` in Drive and continue from where it stopped.
"""))
    cells.append(_cell("code", """\
import subprocess, sys
subprocess.run(
    [sys.executable, 'experiments/run_pilot.py',
     '--matrix', 'configs/sweep/pilot.yaml'],
    cwd='/content/lwff',
    check=False,  # don't abort the notebook on one bad cell — sequencer reports
)
"""))

    # Decision criteria cell
    cells.append(_cell("markdown", """\
## Read the three decision criteria honestly

This cell prints exactly the three numbers that decide whether to spend more compute. **Read them as they are.** If they don't all support the conjecture, the paper reframes — that's a legitimate outcome, not a failure.
"""))
    cells.append(_cell("code", """\
import json, pathlib, statistics
from collections import defaultdict

runs = [json.loads(p.read_text()) for p in pathlib.Path('/content/lwff/results').rglob('run.json')]
runs = [r for r in runs if not r['config'].get('smoke', False)]
by_cell_acc = defaultdict(list)
by_cell_cka = defaultdict(list)
by_cell_gate = defaultdict(list)
for r in runs:
    key = (r['config']['model'], r['config']['dataset'])
    by_cell_acc[key].append(r['best_dev_metrics']['accuracy'])
    d = r.get('diagnostics', {}) or {}
    if 'cka_early_late' in d:
        by_cell_cka[key].append(d['cka_early_late'])
    if 'gate_alpha_final' in d:
        by_cell_gate[key].append(d['gate_alpha_final'])

print(f'Loaded {len(runs)} non-smoke run records.\\n')
print(f'{"model":<24} {"dset":<6} {"accuracy":<18} {"CKA(L/3,L)":<14} {"gate α"}')
for (m, d), accs in sorted(by_cell_acc.items()):
    acc_str = f'{statistics.mean(accs):.4f} ± {statistics.stdev(accs) if len(accs)>1 else 0:.4f}'
    cka_vals = by_cell_cka.get((m, d), [])
    cka_str = f'{statistics.mean(cka_vals):.4f}' if cka_vals else '—'
    gate_vals = by_cell_gate.get((m, d), [])
    gate_str = f'{statistics.mean(gate_vals):.4f}' if gate_vals else '—'
    print(f'  {m:<24} {d:<6} {acc_str:<18} {cka_str:<14} {gate_str}')

print('\\n=== Decision criteria ===')
tf_cka = by_cell_cka.get(('tensor_fused', 'sst2'), [])
rh_cka = by_cell_cka.get(('residual_highway', 'sst2'), [])
rh_acc = by_cell_acc.get(('residual_highway', 'sst2'), [])
lc_acc = by_cell_acc.get(('linear_concat', 'sst2'), [])

verdicts = []
if tf_cka:
    c1 = statistics.mean(tf_cka)
    v = c1 >= 0.9
    verdicts.append(v)
    print(f'  1. CKA(L/3,L) for tensor_fused on SST-2:     {c1:.4f}  (target ≥ 0.90)  → {"PASS" if v else "FAIL"}')
if rh_cka:
    c2 = statistics.mean(rh_cka)
    v = c2 < 0.85
    verdicts.append(v)
    print(f'  2. CKA(L/3,L) for residual_highway on SST-2: {c2:.4f}  (target < 0.85)  → {"PASS" if v else "FAIL"}')
if rh_acc and lc_acc:
    diff = statistics.mean(rh_acc) - statistics.mean(lc_acc)
    v_dir = diff > 0
    verdicts.append(v_dir)
    print(f'  3. residual_highway − linear_concat on SST-2: {diff:+.4f}  (need > 0; check p-value via aggregate.py)')

if verdicts and all(verdicts):
    print('\\n→ All three direction checks pass. Run aggregate.py for the paired-bootstrap p-value.')
    print('  If p < 0.01 on criterion 3, scale up to QNLI / MNLI / RoBERTa-large.')
else:
    print('\\n→ At least one criterion failed. Re-read paper/LIMITATIONS.md and reframe the paper.')
    print('  Do NOT spend more compute hoping the next batch will fix this.')
"""))

    # Aggregation cell
    cells.append(_cell("markdown", """\
## Paired-bootstrap significance test

This produces the `p`-value for criterion 3 (Residual Highway vs Linear Concat), Holm-corrected across all baseline comparisons. The aggregator rejects any run record missing provenance fields (`git_sha`, `config_hash`, `wall_clock_seconds`) — this is the regression guard against the legacy fake-results pattern.
"""))
    cells.append(_cell("code", """\
import subprocess, sys
subprocess.run(
    [sys.executable, 'experiments/aggregate.py'],
    cwd='/content/lwff',
    check=False,
)
"""))

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return notebook


def main() -> int:
    files = collect_bundle()
    sha = _git_sha()
    notebook = build_notebook(files, sha)
    OUTPUT_PATH.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
    total_loc = sum(c.count("\n") for c in files.values())
    size_kb = OUTPUT_PATH.stat().st_size / 1024
    print(
        f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}: "
        f"{len(files)} bundled files, ~{total_loc} LoC, {size_kb:.0f} KB, "
        f"git_sha={sha[:12]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
