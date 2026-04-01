# QAL-A

Python tools for cleaning, analysing, and optimising alumina heater performance data.

This repository has been trimmed down to the code, tests, and lightweight project notes. Large raw files, generated datasets, plots, and model artifacts are intentionally not stored here.

## What is here

- `main.py`: entry point for rebuilding the cleaned data bundle from local raw inputs.
- `src/alumina_optimisation/`: reusable package code for data access, cleaning, shared paths, and regime analysis.
- `optimisation/`: optimisation scripts for linear and nonlinear operating scenarios.
- `dataanalysis/`: analysis and modelling scripts used for exploratory work and model development.
- `tests/`: regression tests for the core package modules.

## Raw inputs

The cleaning pipeline expects the source spreadsheets to be available locally in either:

- `rawdata/`
- `data/raw/`

The code looks for Excel workbooks such as heater HTC data, daily averages, acid shot history, and plant process metrics. Those files are not committed to this repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Common commands

Rebuild the cleaned dataset bundle:

```bash
python3 main.py
```

Run the test suite:

```bash
python3 -m pytest -q
```

Some tests exercise the end-to-end cleaning pipeline and expect the raw Excel workbooks to be present locally.

Regenerate processed outputs with the helper script:

```bash
./scripts/regenerate_processed_data.sh
```

## Notes

- Generated outputs are written locally under the project data folders and should remain untracked.
- Some scripts in `dataanalysis/` and `optimisation/` assume that cleaned outputs already exist.
- If you are starting fresh, place the raw Excel files in `rawdata/` or `data/raw/` before running `main.py`.
