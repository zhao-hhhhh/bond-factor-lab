VENV := .venv
PY := $(VENV)/bin/python
RUFF := $(VENV)/bin/ruff

.PHONY: install sample test lint fetch clean

install:
	test -d $(VENV) || uv venv --python 3.12 $(VENV)
	uv pip install --python $(PY) -e ".[dev]" \
		-i https://pypi.tuna.tsinghua.edu.cn/simple

sample:
	$(PY) scripts/build_sample.py

test:
	$(PY) -m pytest -q

lint:
	$(RUFF) check src tests

fetch:
	$(PY) scripts/fetch_data.py --all --start 2024-01-01

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
