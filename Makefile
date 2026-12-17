PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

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
data:  ## Download IEEE-CIS from Kaggle and build the Parquet cache
	$(PY) -m fraud.data.download
	$(PY) -m fraud.data.load
