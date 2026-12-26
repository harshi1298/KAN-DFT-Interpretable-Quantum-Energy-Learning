# kan-orbital-free-functionals -- task runner.
# Use the project's virtualenv interpreter, e.g.:  make PYTHON=.venv/Scripts/python reproduce   (Windows)
#                                            or:  make PYTHON=.venv/bin/python reproduce        (Linux/macOS)
# On Windows without `make`, run the underlying scripts directly (see README) -- `reproduce`
# mirrors `python scripts/reproduce.py`.
PYTHON ?= python

.PHONY: setup data benchmark interpret figures test lint reproduce clean

setup:  ## Install the pinned CPU stack (+ pykan --no-deps) and the package (editable).
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps pykan==0.2.8
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install -e . --no-deps

data:  ## Generate + cache datasets for every N in the sweep.
	$(PYTHON) scripts/generate_data.py

benchmark:  ## Accuracy sweep + learning curve + functional derivative -> results/benchmark.json
	$(PYTHON) scripts/run_benchmark.py

interpret:  ## PCA-KAN vs PCA-MLP interpretability -> results/interpretability.json
	$(PYTHON) scripts/run_interpretability.py

figures:  ## Regenerate all figures from the results JSON.
	$(PYTHON) scripts/make_figures.py

test:  ## Run the pytest suite (fast/tiny profile).
	$(PYTHON) -m pytest -q

lint:  ## Ruff lint.
	$(PYTHON) -m ruff check .

reproduce:  ## Full pipeline: data -> benchmark -> interpret -> figures -> RESULTS.md
	$(PYTHON) scripts/reproduce.py

clean:  ## Remove regenerable caches/artifacts (keeps committed figures).
	rm -rf data results .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
