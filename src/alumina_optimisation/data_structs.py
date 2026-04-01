"""Global, importable data structures built from cleaned_data.json."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .data_access import load_cleaned_json
from .paths import DATA_PROCESSED_DIR

CLEANED_BUNDLE: dict[str, Any] = {}
HEAT_EXCHANGER_NAME_MAP: dict[str, str] = {}
HEAT_EXCHANGER_COLUMN_MAP: dict[str, str] = {}
ACID_COLUMN_MAP: dict[str, str] = {}
ANALYSIS: dict[str, Any] = {}

HEATER_DF = pd.DataFrame()
ACID_SHOT_DF = pd.DataFrame()
ACID_SHOT_UNIT2_DF = pd.DataFrame()
ACID_SHOT_UNIT2_11_19_DF = pd.DataFrame()
HEATER_DF_BY_TRAIN: dict[str, pd.DataFrame] = {}
PROCESS_DAILY_DF = pd.DataFrame()
HEATER_FRAME_DF = pd.DataFrame()
HEATER_FRAMES_BY_HEATER: dict[str, pd.DataFrame] = {}


def load_global_data_structs(filename: str = "cleaned_data.json") -> dict[str, Any]:
    """Load cleaned bundle and populate global dictionaries/dataframes."""
    global CLEANED_BUNDLE
    global HEAT_EXCHANGER_NAME_MAP
    global HEAT_EXCHANGER_COLUMN_MAP
    global ACID_COLUMN_MAP
    global ANALYSIS
    global HEATER_DF
    global ACID_SHOT_DF
    global ACID_SHOT_UNIT2_DF
    global ACID_SHOT_UNIT2_11_19_DF
    global HEATER_DF_BY_TRAIN
    global PROCESS_DAILY_DF
    global HEATER_FRAME_DF
    global HEATER_FRAMES_BY_HEATER

    bundle = load_cleaned_json(filename)
    CLEANED_BUNDLE = bundle

    metadata = bundle.get("metadata", {})
    datasets = bundle.get("datasets", {})

    HEAT_EXCHANGER_NAME_MAP = dict(metadata.get("heat_exchanger_name_map", {}))
    HEAT_EXCHANGER_COLUMN_MAP = dict(metadata.get("heat_exchanger_column_map", {}))
    ACID_COLUMN_MAP = dict(metadata.get("acid_column_map", {}))
    ANALYSIS = dict(bundle.get("analysis", {}))

    HEATER_DF = pd.DataFrame(datasets.get("heater_records", []))
    ACID_SHOT_DF = pd.DataFrame(datasets.get("acid_shot_records", []))
    ACID_SHOT_UNIT2_DF = pd.DataFrame(datasets.get("acid_shot_unit2_records", []))
    ACID_SHOT_UNIT2_11_19_DF = pd.DataFrame(datasets.get("acid_shot_unit2_11_19_records", []))
    HEATER_DF_BY_TRAIN = {
        train: pd.DataFrame(records)
        for train, records in datasets.get("heater_records_by_train", {}).items()
    }
    PROCESS_DAILY_DF = pd.DataFrame(datasets.get("plant_daily_records", []))
    HEATER_FRAME_DF = pd.DataFrame(datasets.get("heater_frame_records", []))
    HEATER_FRAMES_BY_HEATER = {
        heater_id: pd.DataFrame(payload.get("heater_records", []))
        for heater_id, payload in datasets.get("heater_frames_by_heater", {}).items()
    }
    return bundle


def get_train_df(train: str) -> pd.DataFrame:
    """Return train-separated cleaned heater dataframe (A/B/C/D)."""
    return HEATER_DF_BY_TRAIN.get(train.upper(), pd.DataFrame()).copy()


def get_heater_frame_df(heater_id: str) -> pd.DataFrame:
    """Return heater-centric dataframe for a single heater id."""
    return HEATER_FRAMES_BY_HEATER.get(heater_id.upper(), pd.DataFrame()).copy()


if (DATA_PROCESSED_DIR / "cleaned_data.json").exists():
    try:
        load_global_data_structs("cleaned_data.json")
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        # Allow the pipeline to boot even if the generated bundle is absent or corrupted.
        pass
