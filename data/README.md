# Data Directory Contract

This folder is the shared data contract for the project.

- `raw/`: Drop original source files (Excel, CSV, etc.)
- `interim/`: Temporary transformed data during analysis
- `processed/`: Final cleaned datasets for modelling and optimisation
- `external/`: Reference datasets from external sources

Team rule:
- Keep large data files out of git (already enforced in `.gitignore`).
- Prefer writing reusable cleaned outputs to `data/processed/cleaned_data.json`.
