PYTHON ?= python3
VENV ?= .venv
VENV_BIN := $(VENV)/bin
ifeq ($(OS),Windows_NT)
	PYTHON := python
	VENV_BIN := $(VENV)/Scripts
endif

PIP := $(VENV_BIN)/pip
PY := $(VENV_BIN)/python
PYTEST := $(VENV_BIN)/pytest

.PHONY: help venv install test bench run clean docker-build docker-run

help:
	@echo "Targets: venv, install, test, bench, run, docker-build, docker-run, clean"

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(PIP) install --no-deps -r requirements.txt -r requirements-dev.txt
	$(PIP) install --no-deps -e .

test:
	PYTHONPATH=src $(PYTEST)

bench:
	PYTHONPATH=src $(PY) benchmarks/run_benchmark.py

run:
	PYTHONPATH=src $(PY) -m bondengine.cli --bonds data/sample_bonds.csv --curve data/sample_curve.csv --holidays data/sample_holidays.csv --orders data/sample_orders.csv --out-dir out

docker-build:
	docker build -t bondengine:0.1.0 .

docker-run: docker-build
	docker run --rm -v "$(PWD)/out:/app/out" bondengine:0.1.0

clean:
	rm -rf out .pytest_cache .hypothesis build dist src/*.egg-info
