"""Utilities for loading shared project datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .paths import DATA_PROCESSED_DIR, DATA_RAW_DIR

EXCEL_EXTENSIONS = (".xlsx", ".xls", ".xlsm")


def list_excel_files(directory: Path | None = None) -> list[Path]:
    """Return sorted Excel files from the raw-data directory."""
    target = directory or DATA_RAW_DIR
    if not target.exists():
        return []
    return sorted(
        [path for path in target.iterdir() if path.is_file() and path.suffix.lower() in EXCEL_EXTENSIONS]
    )


def load_excel(filename: str, sheet_name: str | int | None = 0):
    """Load an Excel file from data/raw using pandas."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to read Excel files. Install requirements.txt first.") from exc

    path = DATA_RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found: {path}")

    return pd.read_excel(path, sheet_name=sheet_name)


def load_cleaned_json(filename: str = "cleaned_data.json") -> Any:
    """Load cleaned JSON data from data/processed."""
    path = DATA_PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_cleaned_json(data: Any, filename: str = "cleaned_data.json") -> Path:
    """Persist cleaned JSON data to data/processed."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED_DIR / filename
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    return path
