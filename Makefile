# LWFF: Layer-Wise Feature Fusion — Makefile
# Phase 5 of the rewrite plan: tests gate before any A100 spend.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

.PHONY: help install install-dev test smoke lint format clean tag-rewrite-start verify-no-simulation

help:
	@echo "Targets:"
	@echo "  install         Install runtime deps"
	@echo "  install-dev     Install runtime + dev deps (pytest, ruff, black)"
	@echo "  test            Run pytest suite"
	@echo "  smoke           1-epoch training smoke test on 100 SST-2 examples for every model"
	@echo "  verify-no-simulation  Grep guard: src/ and experiments/ must contain no FAST_DRY_RUN code"
	@echo "  lint            Run ruff"
	@echo "  format          Run black + ruff --fix"
	@echo "  clean           Remove __pycache__, .pytest_cache, build artifacts"

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev,viz]"

test:
	$(PYTHON) -m pytest tests/

smoke:
	$(PYTHON) experiments/run_train.py --smoke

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
