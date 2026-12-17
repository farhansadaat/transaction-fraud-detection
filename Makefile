PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
# Import the package from src/ directly, so commands work even if macOS hides the
# editable-install .pth file (Python skips hidden .pth files).
export PYTHONPATH := $(CURDIR)/src

.PHONY: setup lint format typecheck test check

setup:  ## Create venv and install all dependencies (Python 3.11+)
	python3.12 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[train,dev,notebook]"
	# macOS may flag the editable-install .pth as hidden, which Python then skips.
	-chflags nohidden .venv/lib/python*/site-packages/*.pth 2>/dev/null

lint:  ## Ruff lint + format check
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:  ## Auto-format and fix lint issues
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest

check: lint typecheck test  ## Everything CI runs

.PHONY: data
data:  ## Download the ULB credit-card dataset (public, no login) and build the Parquet cache
	$(PY) -m fraud.data.download
	$(PY) -m fraud.data.load

.PHONY: train mlflow-ui
train:  ## Train all models, pick threshold, write reports/, register best model in MLflow
	MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m fraud.models.train

mlflow-ui:  ## Browse experiments at http://127.0.0.1:5001 (5000 is taken by macOS AirPlay)
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

.PHONY: explain
explain:  ## SHAP global importance + example explanation on a test sample
	MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m fraud.explain.shap_report

.PHONY: serve benchmark
serve:  ## Run the API locally on :8000 (docs at /docs)
	$(PY) -m uvicorn fraud.api.main:app --host 127.0.0.1 --port 8000

benchmark:  ## Latency benchmark against a running API (writes reports/latency.json)
	$(PY) -m fraud.api.benchmark --url http://127.0.0.1:8000 --n 1000

.PHONY: eda
eda:  ## Re-execute the EDA notebook in place
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
