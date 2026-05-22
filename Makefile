# LWFF: Layer-Wise Feature Fusion — Makefile
# Phase 5 of the rewrite plan: tests gate before any A100 spend.

PYTHON ?= python
PIP    ?= $(PYTHON) -m pip

# All 9 models smoke-tested by `make smoke`. Override SMOKE_MODELS to test a subset.
SMOKE_MODELS ?= monolithic linear_concat weighted_pool layerdrop scalearn scalearn_unfrozen layer_attention_fusion tensor_fused residual_highway
SMOKE_BACKBONE ?= roberta-base
SMOKE_DATASET ?= sst2

.PHONY: help install install-dev test smoke gate lint format clean verify-no-simulation paper-check paper colab-notebook

help:
	@echo "Targets:"
	@echo "  install               Install runtime deps"
	@echo "  install-dev           Install runtime + dev deps (pytest, ruff, black)"
	@echo "  test                  Run pytest suite (~1s)"
	@echo "  smoke                 1-epoch training smoke for every model (~minutes on CPU)"
	@echo "  gate                  Run all pre-A100 gates: verify-no-simulation + test + smoke"
	@echo "  verify-no-simulation  Grep guard: no FAST_DRY_RUN code in src/ or experiments/"
	@echo "  paper-check           Validate paper structure: sections exist + bib keys defined"
	@echo "  paper                 Compile paper to PDF (requires pdflatex + bibtex)"
	@echo "  colab-notebook        (Re)build Layer_Fusion_Pilot.ipynb from src/"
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
	find . -type d \( -name __pycache__ -o -name '*.egg-info' \) -not -path './venv/*' -prune -exec rm -rf {} +
	find . -name .DS_Store -not -path './venv/*' -delete
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist

paper-check:
	@# Verifies the LaTeX project is self-consistent without needing pdflatex.
	@# 1. every section referenced by main.tex exists
	@cd paper && missing=0; \
	for p in $$(grep -oE 'sections/[a-z_]+' main.tex | sort -u); do \
	  if [ ! -f $$p.tex ]; then echo "MISSING: paper/$$p.tex"; missing=1; fi; \
	done; \
	if [ $$missing -ne 0 ]; then exit 1; fi; \
	echo "OK: all 8 section files present"
	@# 2. every \citep/\citet key has a BibTeX entry (tolerates multi-line citations)
	@$(PYTHON) -c "import re,pathlib,sys; \
	root=pathlib.Path('paper'); \
	tex=' '.join(p.read_text() for p in root.glob('sections/*.tex')); \
	cited={k.strip() for m in re.finditer(r'\\\\cite[a-z]*\\{([^}]+)\\}', tex, re.S) for k in m.group(1).split(',')}; \
	defined={m.group(1) for m in re.finditer(r'^@[a-zA-Z]+\\{([^,]+),', (root/'references.bib').read_text(), re.M)}; \
	missing=cited-defined; \
	sys.exit('UNDEFINED bib keys: '+', '.join(sorted(missing))) if missing else print(f'OK: {len(cited)} citations, all defined in references.bib')"

paper:
	@command -v pdflatex >/dev/null 2>&1 || { echo "pdflatex not installed. Install MacTeX/TeX Live."; exit 1; }
	cd paper && pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main

colab-notebook:
	@# Rebuilds Layer_Fusion_Pilot.ipynb from current src/ — run this after any change
	@# to model code, configs, or the training loop so the notebook stays in sync.
	$(PYTHON) scripts/build_colab_notebook.py
