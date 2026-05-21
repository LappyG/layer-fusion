# LWFF: Layer-Wise Feature Fusion — Makefile
# Phase 5 of the rewrite plan: tests gate before any A100 spend.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

# All 9 models smoke-tested by `make smoke`. Override SMOKE_MODELS to test a subset.
SMOKE_MODELS ?= monolithic linear_concat weighted_pool layerdrop scalearn scalearn_unfrozen layer_attention_fusion tensor_fused residual_highway
SMOKE_BACKBONE ?= roberta-base
SMOKE_DATASET ?= sst2

.PHONY: help install install-dev test smoke gate lint format clean verify-no-simulation

help:
	@echo "Targets:"
	@echo "  install               Install runtime deps"
	@echo "  install-dev           Install runtime + dev deps (pytest, ruff, black)"
	@echo "  test                  Run pytest suite (~1s)"
	@echo "  smoke                 1-epoch training smoke for every model (~minutes on CPU)"
	@echo "  gate                  Run all pre-A100 gates: verify-no-simulation + test + smoke"
	@echo "  verify-no-simulation  Grep guard: no FAST_DRY_RUN code in src/ or experiments/"
	@echo "  lint                  Run ruff"
	@echo "  format                Run black + ruff --fix"
	@echo "  clean                 Remove __pycache__, .pytest_cache, build artifacts"

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev,viz]"

test:
	$(PYTHON) -m pytest tests/

smoke:
	@for model in $(SMOKE_MODELS); do \
	  echo "=== [smoke] $$model on $(SMOKE_DATASET) / $(SMOKE_BACKBONE) ==="; \
	  $(PYTHON) experiments/run_train.py --model $$model --dataset $(SMOKE_DATASET) --backbone $(SMOKE_BACKBONE) --smoke \
	    || { echo "[smoke] FAILED on $$model"; exit 1; }; \
	done
	@echo "[smoke] ALL 9 MODELS PASSED"

gate: verify-no-simulation test smoke
	@echo "[gate] all pre-A100 gates passed"

verify-no-simulation:
	@# Matches ACTUAL code uses of the legacy simulation toggles, not docstring
	@# references. We deliberately allow docstrings/comments to *name* these
	@# strings so future readers know what not to reintroduce.
	@#   - `FAST_DRY_RUN = ...`           assignment
	@#   - `if (not )?FAST_DRY_RUN`       conditional flow
	@#   - `simulated_results = {`        the hardcoded fake-result dict definition
	@if grep -RnE '(\bFAST_DRY_RUN\s*=|\bif[[:space:]]+(not[[:space:]]+)?FAST_DRY_RUN\b|\bsimulated_results\s*=\s*\{)' src/ experiments/ 2>/dev/null; then \
	  echo "FAIL: simulation code found in src/ or experiments/"; exit 1; \
	else \
	  echo "OK: no simulation code in src/ or experiments/"; \
	fi

lint:
	$(PYTHON) -m ruff check src/ experiments/ tests/

format:
	$(PYTHON) -m black src/ experiments/ tests/
	$(PYTHON) -m ruff check --fix src/ experiments/ tests/

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
