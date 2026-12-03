PY ?= python3

.PHONY: report test

report:
	$(PY) scripts/make_report.py

test:
	$(PY) -m pytest -q
