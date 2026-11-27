VENV := .venv
PY := $(VENV)/bin/python
RUFF := $(VENV)/bin/ruff

.PHONY: install sample test lint fetch report notebook clean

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
	$(PY) scripts/fetch_data.py --all --start 2017-01-01 --start-year 2016

report:
	$(PY) scripts/factor_report.py --horizon 20 --out reports/factors_20d.md

notebook:
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
