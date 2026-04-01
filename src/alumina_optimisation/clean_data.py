"""Regime-aware cleaning for heaters 11-19 (trains A-D) plus acid-shot and U2 daily datasets."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

from .paths import DATA_PROCESSED_DIR, DATA_RAW_DIR, PROJECT_ROOT

TRAINS = ("A", "B", "C", "D")
HEATER_NUMBERS = tuple(range(11, 20))
TARGET_HEATER_IDS = [f"{heater}{train}" for heater in HEATER_NUMBERS for train in TRAINS]

HEAT_EXCHANGER_NAME_MAP = {
    hx_id: f"Heat Exchanger {int(hx_id[:-1])}, Train {hx_id[-1]}"
    for hx_id in TARGET_HEATER_IDS
}
HEAT_EXCHANGER_COLUMN_MAP = {
    **{f"HTC_{hx_id}": f"HTC ({HEAT_EXCHANGER_NAME_MAP[hx_id]})" for hx_id in TARGET_HEATER_IDS},
    **{f"OUTLET_TEMP_{hx_id}": f"Outlet Temperature ({HEAT_EXCHANGER_NAME_MAP[hx_id]})" for hx_id in TARGET_HEATER_IDS},
    "U2_EAST_PUMP_FLOW": "U2 East Change Pump Flow (kL/hr)",
    "U2_WEST_PUMP_FLOW": "U2 West Change Pump Flow (kL/hr)",
}
ACID_SHOT_COLUMN_MAP = {
    "shot_start_time": "Shot Start Time",
    "shot_finish_time": "Shot Finish Time",
    "shot": "Shot",
    "dol": "Days Online",
    "shot_volume_kl": "Shot Volume (kL)",
    "acid_mixing_time_h": "Acid Mixing Time (h)",
    "shot_duration_h": "Shot Duration (h)",
    "start_strength_t_per_kl": "Start Strength (%t/kL)",
    "finish_strength_t_per_kl": "Finish Strength (%t/kL)",
    "mean_acid_shot_temp_c": "Mean Acid Shot Temp (C)",
    "max_acid_temp_c": "Max Acid Temp (C)",
    "scale_removed_t": "Scale Removed (t)",
    "scaling_rate_t_per_d": "Scaling Rate (t/d)",
    "train": "Inferred Train",
    "shot_train": "Shot Train Code",
    "unit_number": "Unit Number",
    "pressure_side": "Pressure Side",
    "plant_area": "Plant Area",
    "heater_bank_label": "Affected Heater Bank",
    "heater_numbers": "Affected Heater Numbers",
    "heater_ids": "Affected Heater IDs",
    "heater_count": "Affected Heater Count",
    "is_unit2": "Is Unit 2 Shot",
    "is_unit2_heater_11_19": "Maps to Unit 2 Heaters 11-19",
    "is_evap": "Is Evap Shot",
    "shot_code_normalized": "Normalized Shot Code",
}
PROCESS_METRIC_SPECS = (
    {
        "column": "avg_liquor_silica_to_caustic_ratio",
        "filename": "Si Solids and MaxHT VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 2,
        "value_col": 3,
        "label": "Average Liquor Silica to Caustic Ratio",
    },
    {
        "column": "avg_liquor_solids_g_l",
        "filename": "Si Solids and MaxHT VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 6,
        "value_col": 7,
        "label": "Average Liquor Solids (g/L)",
    },
    {
        "column": "avg_maxht_dose",
        "filename": "Si Solids and MaxHT VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 6,
        "value_col": 8,
        "label": "Average MaxHT Dose",
    },
    {
        "column": "avg_liquor_caustic_conc_g_l",
        "filename": "Si Solids and MaxHT VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 6,
        "value_col": 9,
        "label": "Average Liquor Caustic Concentration (g/L)",
    },
    {
        "column": "avg_liquor_caustic_ratio",
        "filename": "Si Solids and MaxHT VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 6,
        "value_col": 10,
        "label": "Average Liquor Caustic Ratio",
    },
    {
        "column": "avg_liquor_ac_g_l",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 2,
        "value_col": 3,
        "label": "Average Liquor A/C (g/L)",
    },
    {
        "column": "avg_steam_600kpa_mono_tph",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 5,
        "label": "Average 600 kPa Mono Usage (t/h)",
    },
    {
        "column": "avg_steam_600kpa_tri_tph",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 6,
        "label": "Average 600 kPa Tri Usage (t/h)",
    },
    {
        "column": "avg_steam_600kpa_a_evap_tph",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 7,
        "label": "Average 600 kPa A Evap Usage (t/h)",
    },
    {
        "column": "avg_steam_600kpa_b_evap_tph",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 8,
        "label": "Average 600 kPa B Evap Usage (t/h)",
    },
    {
        "column": "avg_u1_600_valve_opening",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 9,
        "label": "Average U1 600 Valve Opening",
    },
    {
        "column": "avg_u2_600_valve_opening",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 10,
        "label": "Average U2 600 Valve Opening",
    },
    {
        "column": "avg_u3_600_valve_opening",
        "filename": "600kpa and liquor AtoC VALUES.xlsx",
        "sheet_name": "Sheet1",
        "time_col": 4,
        "value_col": 11,
        "label": "Average U3 600 Valve Opening",
    },
)
PROCESS_METRIC_COLUMN_MAP = {f"plant_{spec['column']}": spec["label"] for spec in PROCESS_METRIC_SPECS}


def _raw_dirs(raw_dir: Path | None = None) -> list[Path]:
    if raw_dir is not None:
        dirs = [Path(raw_dir)]
    else:
        dirs = [PROJECT_ROOT / "rawdata", DATA_RAW_DIR]
    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


PREFERRED_SOURCE_PATTERNS = {
    _norm_name("HTC Data VALUES"): (
        _norm_name("HTC Data VALUES EXTENDED"),
        _norm_name("HTC Data VALUES"),
    ),
    _norm_name("Si Solids and MaxHT VALUES"): (
        _norm_name("Si Solids and MaxHT VALUES UPDATED"),
        _norm_name("Si Solids and MaxHT VALUES"),
    ),
    _norm_name("Acid Shot History_2022_backup"): (
        _norm_name("Acid Shot History"),
        _norm_name("Acid Shot History_2022_backup"),
    ),
}


def _excel_candidates(raw_dir: Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    for base in _raw_dirs(raw_dir):
        if not base.exists():
            continue
        for p in sorted(base.glob("*.xls*")):
            # Ignore transient Excel lock files.
            if p.name.startswith("~$"):
                continue
            candidates.append(p)
    return candidates


def _preferred_source_rank(target: Path, candidate: Path) -> tuple[int, int]:
    target_norm = _norm_name(target.stem)
    candidate_norm = _norm_name(candidate.stem)
    preferred = PREFERRED_SOURCE_PATTERNS.get(target_norm, ())
    for idx, pattern in enumerate(preferred):
        if candidate_norm == pattern:
            return (0, idx)
    for idx, pattern in enumerate(preferred):
        if pattern in candidate_norm:
            return (1, idx)
    return (2, len(preferred))


def _resolve_excel_path(filename: str | Path, raw_dir: Path | None = None) -> Path:
    path = Path(filename)
    if path.is_absolute():
        if path.exists():
            return path
        raise FileNotFoundError(f"Excel file not found: {path}")

    search_dirs = _raw_dirs(raw_dir)
    all_candidates = _excel_candidates(raw_dir)
    target = _norm_name(path.stem)
    preferred_patterns = PREFERRED_SOURCE_PATTERNS.get(target, ())
    matches: list[Path] = []
    for candidate in all_candidates:
        candidate_norm = _norm_name(candidate.stem)
        preferred_match = any(pattern == candidate_norm or pattern in candidate_norm for pattern in preferred_patterns)
        if candidate.name == path.name or candidate_norm.startswith(target) or target in candidate_norm or preferred_match:
            matches.append(candidate)

    if matches:
        dir_rank = {str(d.resolve()) if d.exists() else str(d): idx for idx, d in enumerate(search_dirs)}

        def candidate_key(candidate: Path) -> tuple[int, int, int, int, float, str]:
            preferred_rank, preferred_order = _preferred_source_rank(path, candidate)
            exact_name = 0 if candidate.name == path.name else 1
            exact_stem = 0 if _norm_name(candidate.stem) == target else 1
            base_key = str(candidate.parent.resolve()) if candidate.parent.exists() else str(candidate.parent)
            location_rank = dir_rank.get(base_key, len(search_dirs))
            return (
                preferred_rank,
                preferred_order,
                exact_name,
                exact_stem,
                -candidate.stat().st_mtime,
                f"{location_rank}:{candidate.name.lower()}",
            )

        return sorted(matches, key=candidate_key)[0]

    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(f"Excel file '{filename}' not found. Searched: {searched}")


def _columns_with_prefix(df: pd.DataFrame, prefix: str) -> list[str]:
    return [c for c in df.columns if c.startswith(f"{prefix}_")]


def _columns_for_train(df: pd.DataFrame, prefix: str, train: str) -> list[str]:
    return [c for c in _columns_with_prefix(df, prefix) if c.endswith(train)]


def _python_records(df: pd.DataFrame) -> list[dict[str, object]]:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out = out.where(pd.notna(out), None)
    return out.to_dict(orient="records")


def _coerce_numeric_text_to_zero(series: pd.Series) -> pd.Series:
    """
    Convert a series to numeric and map non-empty non-numeric text cells to 0.

    Empty cells remain NaN.
    """
    raw = series.copy()
    numeric = pd.to_numeric(raw, errors="coerce")
    raw_str = raw.astype(str).str.strip()
    text_mask = raw.notna() & raw_str.ne("") & raw_str.ne("nan") & numeric.isna()
    numeric.loc[text_mask] = 0.0
    return numeric


def split_iqr_kept_removed(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    iqr_multiplier: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    numeric_cols = columns or work.select_dtypes(include="number").columns.tolist()
    if not numeric_cols:
        return work.reset_index(drop=True), pd.DataFrame(columns=work.columns)

    keep_mask = pd.Series(True, index=work.index)
    for col in numeric_cols:
        s = pd.to_numeric(work[col], errors="coerce")
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        low = q1 - iqr_multiplier * iqr
        high = q3 + iqr_multiplier * iqr
        keep_mask &= s.between(low, high) | s.isna()

    kept = work.loc[keep_mask].copy()
    removed = work.loc[~keep_mask].copy()
    if "Time" in kept.columns:
        kept = kept.sort_values("Time")
        removed = removed.sort_values("Time")
    return kept.reset_index(drop=True), removed.reset_index(drop=True)


def clean_iqr(df: pd.DataFrame, columns: list[str] | None = None, iqr_multiplier: float = 1.5) -> pd.DataFrame:
    kept, _removed = split_iqr_kept_removed(df, columns=columns, iqr_multiplier=iqr_multiplier)
    return kept


def _extract_sheet(path: Path, sheet_name: str, prefix: str) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None)
    headers = raw.iloc[2].apply(lambda x: "" if pd.isna(x) else str(x).strip())

    date_idx = next((int(i) for i, label in headers.items() if str(label).lower() in {"date", "time"}), None)
    if date_idx is None:
        raise ValueError(f"No date/time column found in sheet '{sheet_name}'.")

    heater_idx = {str(label): int(i) for i, label in headers.items() if str(label) in TARGET_HEATER_IDS}
    keep = [date_idx] + [heater_idx[h] for h in TARGET_HEATER_IDS if h in heater_idx]

    df = raw.iloc[3:, keep].copy()
    df.columns = ["Time"] + [f"{prefix}_{h}" for h in TARGET_HEATER_IDS if h in heater_idx]
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).reset_index(drop=True)

    for col in df.columns:
        if col != "Time":
            df[col] = _coerce_numeric_text_to_zero(df[col])
    return df


def load_htc_outlet_heaters_df(
    filename: str | Path = "HTC Data VALUES.xlsx",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    path = _resolve_excel_path(filename, raw_dir=raw_dir)
    htc = _extract_sheet(path, "HTC", "HTC")
    outlet = _extract_sheet(path, "Outlet Temperature", "OUTLET_TEMP")
    merged = pd.merge(htc, outlet, on="Time", how="outer")

    ordered = ["Time"] + [f"HTC_{h}" for h in TARGET_HEATER_IDS] + [f"OUTLET_TEMP_{h}" for h in TARGET_HEATER_IDS]
    for col in ordered:
        if col not in merged.columns:
            merged[col] = float("nan")
    return merged[ordered].sort_values("Time").reset_index(drop=True)


def load_u2_daily_pump_flows_df(
    filename: str | Path = "U2_1day_average (1).xlsx",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    path = _resolve_excel_path(filename, raw_dir=raw_dir)
    raw = pd.read_excel(path, sheet_name="1 Day Average", header=None)

    row0 = raw.iloc[0].apply(lambda x: "" if pd.isna(x) else str(x).strip())
    row2 = raw.iloc[2].apply(lambda x: "" if pd.isna(x) else str(x).strip())

    date_idx = next((int(i) for i, v in row2.items() if str(v).lower() == "date"), None)
    if date_idx is None:
        raise ValueError("No Date column found in U2 daily workbook.")

    flow_tags = {
        "U2_EAST_PUMP_FLOW": "D2EChg:FCPV",
        "U2_WEST_PUMP_FLOW": "D2WChg:FCPV",
    }
    flow_idx: dict[str, int] = {}
    for column_name, tag in flow_tags.items():
        idx = next((int(i) for i, value in row0.items() if str(value).strip() == tag), None)
        if idx is not None:
            flow_idx[column_name] = idx

    if len(flow_idx) != len(flow_tags):
        missing = sorted(set(flow_tags) - set(flow_idx))
        raise ValueError(f"Missing expected U2 pump-flow columns: {missing}")

    keep = [date_idx] + [flow_idx[name] for name in flow_tags]
    df = raw.iloc[3:, keep].copy()
    df.columns = ["Time"] + list(flow_tags)
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    for col in df.columns:
        if col != "Time":
            df[col] = _coerce_numeric_text_to_zero(df[col])
    return df


def load_u2_daily_heaters_df(
    filename: str | Path = "U2_1day_average (1).xlsx",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    # Backward-compatible wrapper: U2 daily inputs are now the east/west change-pump flows.
    return load_u2_daily_pump_flows_df(filename=filename, raw_dir=raw_dir)


def load_days_online_heaters_df(
    filename: str | Path = "HTC Data VALUES.xlsx",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    path = _resolve_excel_path(filename, raw_dir=raw_dir)
    return _extract_sheet(path, "Days Online", "DAYS_ONLINE")


def _load_process_metric_series(
    path: Path,
    sheet_name: str,
    time_col: int,
    value_col: int,
    column_name: str,
) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=sheet_name, header=None)
    df = pd.DataFrame(
        {
            "Time": pd.to_datetime(raw.iloc[2:, time_col], errors="coerce"),
            column_name: pd.to_numeric(raw.iloc[2:, value_col], errors="coerce"),
        }
    )
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
    if df.empty:
        return df
    return df.groupby("Time", as_index=False)[column_name].mean()


def load_process_metrics_df(raw_dir: Path | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    resolved_paths: dict[str, Path] = {}
    for spec in PROCESS_METRIC_SPECS:
        filename = str(spec["filename"])
        if filename not in resolved_paths:
            resolved_paths[filename] = _resolve_excel_path(filename, raw_dir=raw_dir)
        frames.append(
            _load_process_metric_series(
                path=resolved_paths[filename],
                sheet_name=str(spec["sheet_name"]),
                time_col=int(spec["time_col"]),
                value_col=int(spec["value_col"]),
                column_name=str(spec["column"]),
            )
        )

    if not frames:
        return pd.DataFrame(columns=["Time"])

    merged = frames[0]
    for frame in frames[1:]:
        merged = pd.merge(merged, frame, on="Time", how="outer")
    return merged.sort_values("Time").reset_index(drop=True)


def build_daily_process_metrics_df(process_df: pd.DataFrame) -> pd.DataFrame:
    if process_df.empty or "Time" not in process_df.columns:
        return pd.DataFrame(columns=["Time"] + [spec["column"] for spec in PROCESS_METRIC_SPECS])

    daily = process_df.copy()
    daily["Time"] = pd.to_datetime(daily["Time"], errors="coerce").dt.floor("D")
    value_cols = [c for c in daily.columns if c != "Time"]
    grouped = daily.groupby("Time", as_index=False)[value_cols].mean(numeric_only=True)
    grouped = grouped.rename(columns={col: f"plant_{col}" for col in value_cols})
    return grouped.sort_values("Time").reset_index(drop=True)


def _heater_ids_for_scope(unit_number: float | int | None, pressure_side: str | None, shot_train: str | None) -> list[str]:
    if unit_number != 2 or pressure_side not in {"LP", "HP"} or shot_train not in set(TRAINS):
        return []
    numbers = range(11, 16) if pressure_side == "LP" else range(16, 20)
    return [f"{num}{shot_train}" for num in numbers]


def _decode_shot_code(shot: object) -> dict[str, object]:
    raw = "" if pd.isna(shot) else str(shot).upper().strip()
    if not raw:
        return {
            "shot_code_normalized": pd.NA,
            "shot_train": pd.NA,
            "unit_number": pd.NA,
            "pressure_side": pd.NA,
            "plant_area": pd.NA,
            "heater_bank_label": pd.NA,
            "heater_numbers": [],
            "heater_ids": [],
            "heater_count": 0,
            "is_unit2": False,
            "is_unit2_heater_11_19": False,
            "is_evap": False,
        }

    shot_train = raw[0] if raw and raw[0].isalpha() else pd.NA
    unit_match = re.search(r"(\d+)$", raw)
    unit_number = int(unit_match.group(1)) if unit_match else pd.NA

    is_evap = "EVAP" in raw
    if is_evap:
        pressure_side = "EVAP"
        plant_area = "EVAP"
    elif "HP" in raw or (len(raw) >= 2 and raw[1] == "H"):
        pressure_side = "HP"
        plant_area = "SL_HEATERS"
    elif "LP" in raw or (len(raw) >= 2 and raw[1] == "L"):
        pressure_side = "LP"
        plant_area = "SL_HEATERS"
    else:
        pressure_side = pd.NA
        plant_area = pd.NA

    heater_ids = _heater_ids_for_scope(
        unit_number=None if pd.isna(unit_number) else int(unit_number),
        pressure_side=None if pd.isna(pressure_side) else str(pressure_side),
        shot_train=None if pd.isna(shot_train) else str(shot_train),
    )
    heater_numbers = [int(h[:-1]) for h in heater_ids]
    heater_bank_label = pd.NA
    if heater_ids:
        heater_bank_label = f"Unit {int(unit_number)} {pressure_side} Train {shot_train}"

    return {
        "shot_code_normalized": raw,
        "shot_train": shot_train,
        "unit_number": unit_number,
        "pressure_side": pressure_side,
        "plant_area": plant_area,
        "heater_bank_label": heater_bank_label,
        "heater_numbers": heater_numbers,
        "heater_ids": heater_ids,
        "heater_count": len(heater_ids),
        "is_unit2": bool(not pd.isna(unit_number) and int(unit_number) == 2),
        "is_unit2_heater_11_19": bool(len(heater_ids) > 0),
        "is_evap": bool(is_evap),
    }


def enrich_acid_shot_history_df(acid_df: pd.DataFrame) -> pd.DataFrame:
    enriched = acid_df.copy()
    decoded = pd.DataFrame([_decode_shot_code(value) for value in enriched.get("shot", pd.Series(dtype=object))])
    if not decoded.empty:
        decoded.index = enriched.index
        enriched = pd.concat([enriched, decoded], axis=1)
    return enriched


def unit2_heater_11_19_acid_shots_df(acid_df: pd.DataFrame) -> pd.DataFrame:
    if "is_unit2_heater_11_19" not in acid_df.columns:
        acid_df = enrich_acid_shot_history_df(acid_df)
    return acid_df[acid_df["is_unit2_heater_11_19"] == True].reset_index(drop=True)


def unit2_acid_shots_df(acid_df: pd.DataFrame) -> pd.DataFrame:
    if "is_unit2" not in acid_df.columns:
        acid_df = enrich_acid_shot_history_df(acid_df)
    return acid_df[acid_df["is_unit2"] == True].reset_index(drop=True)


def _signal_regimes(signal: pd.Series) -> tuple[pd.Series, pd.Series, float]:
    smooth = pd.to_numeric(signal, errors="coerce").rolling(5, center=True, min_periods=1).median()
    valid = smooth.notna()
    if valid.sum() == 0:
        regime_id = pd.Series(-1, index=signal.index, dtype="int64")
        on_state = pd.Series(False, index=signal.index)
        return regime_id, on_state, float("nan")

    q20 = smooth[valid].quantile(0.2)
    q80 = smooth[valid].quantile(0.8)
    threshold = (q20 + q80) / 2.0
    on_state = (smooth >= threshold).fillna(False)
    change = on_state.ne(on_state.shift(fill_value=on_state.iloc[0]))
    regime_id = change.cumsum().astype("int64")
    regime_id = regime_id.where(valid, -1)
    return regime_id, on_state, float(threshold)


def _train_regimes(df: pd.DataFrame, train: str) -> tuple[pd.Series, pd.Series, float]:
    cols = _columns_for_train(df, "OUTLET_TEMP", train)
    if not cols:
        regime_id = pd.Series(-1, index=df.index, dtype="int64")
        on_state = pd.Series(False, index=df.index)
        return regime_id, on_state, float("nan")

    mean_series = df[cols].mean(axis=1, skipna=True)
    return _signal_regimes(mean_series)


def _heater_regimes(df: pd.DataFrame, heater_id: str) -> tuple[pd.Series, pd.Series, float]:
    outlet_col = f"OUTLET_TEMP_{heater_id}"
    if outlet_col not in df.columns:
        regime_id = pd.Series(-1, index=df.index, dtype="int64")
        on_state = pd.Series(False, index=df.index)
        return regime_id, on_state, float("nan")
    return _signal_regimes(df[outlet_col])


def _u2_flow_threshold(series: pd.Series) -> float:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    if valid.empty:
        return float("nan")
    q40 = valid.quantile(0.4)
    q60 = valid.quantile(0.6)
    threshold = (q40 + q60) / 2.0
    return float(max(50.0, threshold))


def _u2_pump_flow_regimes(u2_df: pd.DataFrame) -> tuple[pd.Series, pd.Series, dict[str, float]]:
    required = {"U2_EAST_PUMP_FLOW", "U2_WEST_PUMP_FLOW"}
    if not required.issubset(u2_df.columns):
        regime_id = pd.Series(-1, index=u2_df.index, dtype="int64")
        regime_state = pd.Series("missing", index=u2_df.index, dtype="object")
        return regime_id, regime_state, {"east_threshold": float("nan"), "west_threshold": float("nan")}

    east_flow = pd.to_numeric(u2_df["U2_EAST_PUMP_FLOW"], errors="coerce")
    west_flow = pd.to_numeric(u2_df["U2_WEST_PUMP_FLOW"], errors="coerce")

    east_threshold = _u2_flow_threshold(east_flow)
    west_threshold = _u2_flow_threshold(west_flow)
    transition_threshold = max(25.0, min(east_threshold, west_threshold) * 0.15)

    east_on = east_flow >= east_threshold
    west_on = west_flow >= west_threshold
    transition = (~east_on) & (~west_on) & ((east_flow >= transition_threshold) | (west_flow >= transition_threshold))

    regime_state = pd.Series("both_off", index=u2_df.index, dtype="object")
    regime_state.loc[east_on & ~west_on] = "east_only"
    regime_state.loc[west_on & ~east_on] = "west_only"
    regime_state.loc[east_on & west_on] = "both_on"
    regime_state.loc[transition] = "transition"

    valid = east_flow.notna() | west_flow.notna()
    change = regime_state.ne(regime_state.shift(fill_value=regime_state.iloc[0] if len(regime_state) else "missing"))
    regime_id = change.cumsum().astype("int64")
    regime_id = regime_id.where(valid, -1)
    regime_state = regime_state.where(valid, "missing")
    return regime_id, regime_state, {
        "east_threshold": float(east_threshold),
        "west_threshold": float(west_threshold),
        "transition_threshold": float(transition_threshold),
    }


def _apply_regime_hampel(
    df: pd.DataFrame,
    columns: Iterable[str],
    regime_id: pd.Series,
    window_size: int,
    n_sigma: float,
    preserve_zeros: bool = False,
    preserve_below: float | None = None,
    passes: int = 1,
    max_relative_deviation: float | None = None,
    relative_scale_floor: float = 1.0,
) -> tuple[pd.DataFrame, int]:
    out = df.copy()
    changed = 0

    regimes = sorted(x for x in regime_id.dropna().unique() if int(x) >= 0)
    for col in columns:
        full = pd.to_numeric(out[col], errors="coerce")
        for rid in regimes:
            mask = regime_id == rid
            current = full[mask].copy()
            if current.notna().sum() == 0:
                continue

            for _ in range(max(1, int(passes))):
                med = None
                fit_series = current.copy()
                if preserve_zeros:
                    # Keep zeros unchanged and exclude them from Hampel fitting.
                    fit_series = fit_series.where(fit_series != 0)
                if preserve_below is not None:
                    # Keep low-end values unchanged and exclude them from Hampel fitting.
                    fit_series = fit_series.where(fit_series >= preserve_below)

                outlier = pd.Series(False, index=current.index)
                valid = fit_series.dropna()
                if len(valid) >= max(6, window_size):
                    med = fit_series.rolling(
                        window=window_size,
                        center=True,
                        min_periods=max(3, window_size // 2),
                    ).median()
                    abs_dev = (fit_series - med).abs()
                    mad = abs_dev.rolling(
                        window=window_size,
                        center=True,
                        min_periods=max(3, window_size // 2),
                    ).median()
                    threshold = 1.4826 * mad * n_sigma
                    outlier |= fit_series.notna() & med.notna() & threshold.notna() & (threshold > 0) & (abs_dev > threshold)

                if max_relative_deviation is not None:
                    baseline = current.rolling(
                        window=window_size,
                        center=True,
                        min_periods=max(3, window_size // 2),
                    ).median()
                    rel_abs_dev = (current - baseline).abs()
                    rel_scale = baseline.abs().clip(lower=float(relative_scale_floor))
                    rel_candidate = current.notna() & baseline.notna()
                    if preserve_below is not None:
                        rel_candidate &= current >= preserve_below
                    rel_outlier = (
                        rel_candidate
                        & (rel_abs_dev > float(relative_scale_floor))
                        & ((rel_abs_dev / rel_scale) > float(max_relative_deviation))
                    )
                    outlier |= rel_outlier
                    med = baseline if med is None else med.fillna(baseline)

                if not outlier.any():
                    break

                replaced = current.copy()
                replacement = med
                if replacement is None:
                    replacement = current.rolling(
                        window=window_size,
                        center=True,
                        min_periods=max(3, window_size // 2),
                    ).median()
                replaced.loc[outlier] = replacement.loc[outlier]
                if preserve_zeros:
                    zero_keep = (current == 0) & replacement.abs().fillna(0.0).le(float(relative_scale_floor))
                    replaced = replaced.where(~zero_keep, 0.0)
                if preserve_below is not None:
                    replaced = replaced.where(current >= preserve_below, current)
                changed += int(outlier.sum())
                current = replaced

            out.loc[mask, col] = current.values
    return out, changed


def clean_htc_outlet_u2_by_regime(
    heater_df: pd.DataFrame,
    u2_df: pd.DataFrame,
    htc_window_size: int = 9,
    outlet_window_size: int = 11,
    u2_window_size: int = 9,
    htc_n_sigma: float = 3.5,
    outlet_n_sigma: float = 4.0,
    u2_n_sigma: float = 5.5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    cleaned_heater = heater_df.copy()
    cleaned_u2 = u2_df.copy()

    stats: dict[str, object] = {
        "htc_removed_values": 0,
        "outlet_removed_values": 0,
        "u2_removed_values": 0,
        "train_regimes": {},
        "heater_regimes": {},
        "u2_flow_regimes": {},
    }

    for train in TRAINS:
        train_regime_id, train_on_state, train_threshold = _train_regimes(cleaned_heater, train)
        removed_htc = 0
        removed_out = 0

        heater_ids = [hx for hx in TARGET_HEATER_IDS if hx.endswith(train)]
        for heater_id in heater_ids:
            heater_regime_id, heater_on_state, heater_threshold = _heater_regimes(cleaned_heater, heater_id)
            htc_col = f"HTC_{heater_id}"
            out_col = f"OUTLET_TEMP_{heater_id}"
            if htc_col in cleaned_heater.columns:
                cleaned_heater, removed_single_htc = _apply_regime_hampel(
                    cleaned_heater,
                    [htc_col],
                    heater_regime_id,
                    window_size=htc_window_size,
                    n_sigma=htc_n_sigma,
                    preserve_zeros=True,
                    passes=2,
                    max_relative_deviation=0.35,
                    relative_scale_floor=50.0,
                )
                removed_htc += int(removed_single_htc)
            else:
                removed_single_htc = 0

            if out_col in cleaned_heater.columns:
                cleaned_heater, removed_single_out = _apply_regime_hampel(
                    cleaned_heater,
                    [out_col],
                    heater_regime_id,
                    window_size=outlet_window_size,
                    n_sigma=outlet_n_sigma,
                    passes=2,
                    max_relative_deviation=0.18,
                    relative_scale_floor=5.0,
                )
                removed_out += int(removed_single_out)
            else:
                removed_single_out = 0

            stats["heater_regimes"][heater_id] = {
                "threshold": heater_threshold,
                "windows": int(heater_regime_id[heater_regime_id >= 0].nunique()),
                "on_points": int(heater_on_state.sum()),
                "off_points": int((~heater_on_state).sum()),
                "htc_removed_values": int(removed_single_htc),
                "outlet_removed_values": int(removed_single_out),
            }

        stats["htc_removed_values"] = int(stats["htc_removed_values"]) + removed_htc
        stats["outlet_removed_values"] = int(stats["outlet_removed_values"]) + removed_out

        stats["train_regimes"][train] = {
            "threshold": train_threshold,
            "windows": int(train_regime_id[train_regime_id >= 0].nunique()),
            "on_points": int(train_on_state.sum()),
            "off_points": int((~train_on_state).sum()),
            "htc_removed_values": int(removed_htc),
            "outlet_removed_values": int(removed_out),
            "u2_removed_values": 0,
        }

    u2_removed = 0
    if not cleaned_u2.empty:
        u2_regime_id, u2_regime_state, u2_thresholds = _u2_pump_flow_regimes(cleaned_u2)
        stable_u2_regime_id = u2_regime_id.where(u2_regime_state.isin(["east_only", "west_only", "both_on"]), -1)
        u2_cols = [c for c in ["U2_EAST_PUMP_FLOW", "U2_WEST_PUMP_FLOW"] if c in cleaned_u2.columns]
        if u2_cols:
            cleaned_u2, u2_removed = _apply_regime_hampel(
                cleaned_u2,
                u2_cols,
                stable_u2_regime_id,
                window_size=u2_window_size,
                n_sigma=u2_n_sigma,
                preserve_below=u2_thresholds["transition_threshold"],
            )
        regime_counts = {
            state: int((u2_regime_state == state).sum())
            for state in ["east_only", "west_only", "both_on", "both_off", "transition"]
        }
        stable_regimes = int(stable_u2_regime_id[stable_u2_regime_id >= 0].nunique())
        total_regimes = int(u2_regime_id[u2_regime_id >= 0].nunique())
        stats["u2_removed_values"] = int(u2_removed)
        stats["u2_flow_regimes"] = {
            **u2_thresholds,
            "windows": total_regimes,
            "stable_windows": stable_regimes,
            "regime_state_points": regime_counts,
        }

    cleaned_heater = cleaned_heater.sort_values("Time").reset_index(drop=True)
    if "Time" in cleaned_u2.columns:
        cleaned_u2 = cleaned_u2.sort_values("Time").reset_index(drop=True)
    return cleaned_heater, cleaned_u2, stats


def clean_htc_outlet_by_regime(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> tuple[pd.DataFrame, dict[str, object]]:
    empty_u2 = pd.DataFrame(columns=["Time"])
    # Backward-compatible signature: iqr_multiplier now maps to Hampel strictness.
    sigma_tune = 3.5 + max(0.0, float(iqr_multiplier) - 1.5)
    cleaned, _u2, stats = clean_htc_outlet_u2_by_regime(
        heater_df=df,
        u2_df=empty_u2,
        htc_n_sigma=sigma_tune,
        outlet_n_sigma=sigma_tune + 0.5,
        u2_n_sigma=sigma_tune + 1.0,
    )
    return cleaned, stats


def load_clean_htc_outlet_heaters_df(
    filename: str | Path = "HTC Data VALUES.xlsx",
    iqr_multiplier: float = 1.5,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    df = load_htc_outlet_heaters_df(filename=filename, raw_dir=raw_dir)
    cleaned, _stats = clean_htc_outlet_by_regime(df, iqr_multiplier=iqr_multiplier)
    return cleaned


def split_heater_df_by_train(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if "Time" not in df.columns:
        return {}
    per_train: dict[str, pd.DataFrame] = {}
    for train in TRAINS:
        cols = (
            ["Time"]
            + _columns_for_train(df, "HTC", train)
            + _columns_for_train(df, "OUTLET_TEMP", train)
        )
        cols = [c for c in cols if c in df.columns]
        if len(cols) > 1:
            per_train[train] = df[cols].copy()
    return per_train


def load_acid_shot_history_df(
    filename: str | Path = "Acid Shot History_2022_backup.xlsm",
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    path = _resolve_excel_path(filename, raw_dir=raw_dir)
    raw = pd.read_excel(path, sheet_name="Shot History", header=14)

    rename = {
        "Shot Start Time": "shot_start_time",
        "Shot Finish Time": "shot_finish_time",
        "Shot": "shot",
        "DOL": "dol",
        "Shot Volume (kL)": "shot_volume_kl",
        "Acid Mixing Time (h)": "acid_mixing_time_h",
        "Shot Duration (h)": "shot_duration_h",
        "Start Strength (%t/kL)": "start_strength_t_per_kl",
        "Finish Strength (%t/kL)": "finish_strength_t_per_kl",
        "Mean Acid Shot Temp ('C)": "mean_acid_shot_temp_c",
        "Max Acid Temp ('C)": "max_acid_temp_c",
        "Scale Removed (t)": "scale_removed_t",
        "Scaling Rate (t/d)": "scaling_rate_t_per_d",
    }
    keep = [col for col in rename if col in raw.columns]
    acid = raw[keep].rename(columns=rename).copy()

    acid["shot_start_time"] = pd.to_datetime(acid["shot_start_time"], errors="coerce")
    if "shot_finish_time" in acid.columns:
        acid["shot_finish_time"] = pd.to_datetime(acid["shot_finish_time"], errors="coerce")

    acid["shot"] = acid["shot"].astype(str).str.upper().str.strip().replace({"NAN": pd.NA, "": pd.NA})
    acid["train"] = acid["shot"].str.extract(r"([ABCD])", expand=False)

    for col in acid.columns:
        if col in {"shot_start_time", "shot_finish_time", "shot", "train"}:
            continue
        acid[col] = pd.to_numeric(acid[col], errors="coerce")

    acid = acid.dropna(subset=["shot_start_time", "shot"]).sort_values("shot_start_time").reset_index(drop=True)
    return acid


def clean_acid_shot_history_df(acid_df: pd.DataFrame, iqr_multiplier: float = 2.5) -> tuple[pd.DataFrame, dict[str, int]]:
    cleaned = acid_df.copy()
    numeric_cols = [
        c
        for c in cleaned.columns
        if c not in {"shot_start_time", "shot_finish_time", "shot", "train"}
        and pd.api.types.is_numeric_dtype(cleaned[c])
    ]

    removed = 0
    n_sigma = max(4.0, 3.0 + float(iqr_multiplier))
    for col in numeric_cols:
        s = pd.to_numeric(cleaned[col], errors="coerce")
        valid = s.dropna()
        if len(valid) < 8:
            continue
        median = valid.median()
        mad = (valid - median).abs().median()
        if pd.isna(mad) or mad == 0:
            continue
        robust_z = (s - median).abs() / (1.4826 * mad)
        mask = s.notna() & robust_z.notna() & (robust_z > n_sigma)
        removed += int(mask.sum())
        # Event data: keep rows, null only extreme values.
        cleaned.loc[mask, col] = float("nan")

    return cleaned, {"acid_removed_values": removed, "acid_numeric_columns": len(numeric_cols)}


def _build_dataset_summary(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, value_columns: list[str]) -> dict[str, float | int]:
    total_values = int(raw_df[value_columns].notna().sum().sum()) if value_columns else 0
    removed_values = int((raw_df[value_columns].notna() & cleaned_df[value_columns].isna()).sum().sum()) if value_columns else 0
    removed_fraction = (removed_values / total_values) if total_values else 0.0
    changed_values = 0
    if value_columns:
        for col in value_columns:
            left = pd.to_numeric(raw_df[col], errors="coerce")
            right = pd.to_numeric(cleaned_df[col], errors="coerce")
            both_nan = left.isna() & right.isna()
            diff = (~both_nan) & ~left.eq(right)
            changed_values += int(diff.sum())
    changed_fraction = (changed_values / total_values) if total_values else 0.0
    return {
        "rows_before": int(len(raw_df)),
        "rows_after": int(len(cleaned_df)),
        "total_non_null_values": total_values,
        "removed_values": removed_values,
        "removed_fraction": float(removed_fraction),
        "changed_values": int(changed_values),
        "changed_fraction": float(changed_fraction),
    }


def _smoothing_guard(summary: dict[str, float | int], max_removed_fraction: float) -> dict[str, float | bool]:
    removed_fraction = float(summary.get("changed_fraction", summary.get("removed_fraction", 0.0)))
    return {
        "max_removed_fraction": float(max_removed_fraction),
        "actual_removed_fraction": removed_fraction,
        "pass": bool(removed_fraction <= max_removed_fraction),
    }


def _harshness_check(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, columns: list[str], harsh_col_cutoff: float = 0.2) -> dict[str, object]:
    if not columns:
        return {"max_column_removed_fraction": 0.0, "columns_over_cutoff": [], "harsh": False}

    per_col = {}
    for col in columns:
        before = int(raw_df[col].notna().sum())
        left = pd.to_numeric(raw_df[col], errors="coerce")
        right = pd.to_numeric(cleaned_df[col], errors="coerce")
        both_nan = left.isna() & right.isna()
        changed = int((((~both_nan) & ~left.eq(right))).sum())
        frac = float(changed / before) if before else 0.0
        per_col[col] = frac

    worst = max(per_col.values()) if per_col else 0.0
    over = sorted([col for col, frac in per_col.items() if frac > harsh_col_cutoff])
    return {
        "max_column_removed_fraction": float(worst),
        "columns_over_cutoff": over,
        "harsh": bool(len(over) > 0),
    }


def dump_clean_heater_json(df: pd.DataFrame, output_filename: str = "cleaned_htc_outlet_11_19.json") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / output_filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_python_records(df), f, ensure_ascii=False, indent=2)
    return output_path


def dump_clean_acid_json(df: pd.DataFrame, output_filename: str = "cleaned_acid_shot_history.json") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / output_filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_python_records(df), f, ensure_ascii=False, indent=2)
    return output_path


def _write_records_json(payload: object, output_filename: str) -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / output_filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return output_path


def _safe_json_float(value: object) -> float | None:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return None
    return float(numeric)


def build_daily_acid_summary_df(acid_df: pd.DataFrame) -> pd.DataFrame:
    if acid_df.empty or "shot_start_time" not in acid_df.columns:
        return pd.DataFrame(columns=["Time"])

    acid = acid_df.copy()
    acid["Time"] = pd.to_datetime(acid["shot_start_time"], errors="coerce").dt.floor("D")
    acid = acid.dropna(subset=["Time"])
    if acid.empty:
        return pd.DataFrame(columns=["Time"])

    overall = (
        acid.groupby("Time", as_index=False)
        .agg(
            plant_acid_shot_count=("shot", "count"),
            plant_acid_shot_volume_kl=("shot_volume_kl", "sum"),
            plant_acid_scale_removed_t=("scale_removed_t", "sum"),
            plant_acid_scaling_rate_t_per_d=("scaling_rate_t_per_d", "mean"),
        )
        .sort_values("Time")
        .reset_index(drop=True)
    )

    for train in TRAINS:
        train_df = acid[acid["train"] == train]
        if train_df.empty:
            continue
        summary = (
            train_df.groupby("Time", as_index=False)
            .agg(
                **{
                    f"train_{train.lower()}_acid_shot_count": ("shot", "count"),
                    f"train_{train.lower()}_acid_shot_volume_kl": ("shot_volume_kl", "sum"),
                }
            )
            .sort_values("Time")
            .reset_index(drop=True)
        )
        overall = pd.merge(overall, summary, on="Time", how="left")

    return overall.sort_values("Time").reset_index(drop=True)


def _heater_pressure_group(heater_number: int) -> str:
    return "LP" if heater_number <= 15 else "HP"


def build_heater_frame_df(
    heater_df: pd.DataFrame,
    process_daily_df: pd.DataFrame,
    acid_daily_df: pd.DataFrame,
) -> pd.DataFrame:
    if heater_df.empty or "Time" not in heater_df.columns:
        return pd.DataFrame()

    base = heater_df.copy()
    base["Time"] = pd.to_datetime(base["Time"], errors="coerce")
    base = base.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
    base["date"] = base["Time"].dt.floor("D")

    process_daily = process_daily_df.copy()
    if not process_daily.empty:
        process_daily["date"] = pd.to_datetime(process_daily["Time"], errors="coerce").dt.floor("D")
        process_daily = process_daily.drop(columns=["Time"])

    acid_daily = acid_daily_df.copy()
    if not acid_daily.empty:
        acid_daily["date"] = pd.to_datetime(acid_daily["Time"], errors="coerce").dt.floor("D")
        acid_daily = acid_daily.drop(columns=["Time"])

    fleet_htc_avg = base[_columns_with_prefix(base, "HTC")].mean(axis=1, skipna=True)
    fleet_outlet_avg = base[_columns_with_prefix(base, "OUTLET_TEMP")].mean(axis=1, skipna=True)

    frames: list[pd.DataFrame] = []
    for heater_id in TARGET_HEATER_IDS:
        heater_number = int(heater_id[:-1])
        train = heater_id[-1]
        htc_col = f"HTC_{heater_id}"
        outlet_col = f"OUTLET_TEMP_{heater_id}"
        dol_col = f"DAYS_ONLINE_{heater_id}"

        frame = pd.DataFrame(
            {
                "time": base["Time"],
                "date": base["date"],
                "heater_id": heater_id,
                "heater_number": heater_number,
                "train": train,
                "pressure_group": _heater_pressure_group(heater_number),
                "htc": pd.to_numeric(base.get(htc_col), errors="coerce"),
                "outlet_temp_c": pd.to_numeric(base.get(outlet_col), errors="coerce"),
                "days_online": pd.to_numeric(base.get(dol_col), errors="coerce"),
                "plant_u2_east_pump_flow_kl_hr": pd.to_numeric(base.get("U2_EAST_PUMP_FLOW"), errors="coerce"),
                "plant_u2_west_pump_flow_kl_hr": pd.to_numeric(base.get("U2_WEST_PUMP_FLOW"), errors="coerce"),
                "train_context_avg_htc": base[_columns_for_train(base, "HTC", train)].mean(axis=1, skipna=True),
                "train_context_avg_outlet_temp_c": base[_columns_for_train(base, "OUTLET_TEMP", train)].mean(
                    axis=1, skipna=True
                ),
                "plant_context_avg_htc": fleet_htc_avg,
                "plant_context_avg_outlet_temp_c": fleet_outlet_avg,
            }
        )

        heater_regime_id, heater_on_state, heater_threshold = _heater_regimes(base, heater_id)
        train_regime_id, train_on_state, train_threshold = _train_regimes(base, train)
        frame["heater_regime_id"] = heater_regime_id
        frame["heater_regime_state"] = heater_on_state.map({True: "on", False: "off"})
        frame["heater_regime_threshold"] = heater_threshold
        frame["train_regime_id"] = train_regime_id
        frame["train_context_regime_state"] = train_on_state.map({True: "on", False: "off"})
        frame["train_context_regime_threshold"] = train_threshold

        if not process_daily.empty:
            frame = pd.merge(frame, process_daily, on="date", how="left")
        if not acid_daily.empty:
            frame = pd.merge(frame, acid_daily, on="date", how="left")
        frames.append(frame)

    heater_frame_df = pd.concat(frames, ignore_index=True)
    for col in heater_frame_df.columns:
        if col in {
            "time",
            "date",
            "heater_id",
            "train",
            "pressure_group",
            "heater_regime_state",
            "train_context_regime_state",
        }:
            continue
        try:
            heater_frame_df[col] = pd.to_numeric(heater_frame_df[col])
        except (TypeError, ValueError):
            pass
    return heater_frame_df.sort_values(["heater_id", "time"]).reset_index(drop=True)


def build_heater_grouped_payload(
    heater_frame_df: pd.DataFrame,
    regime_analysis: dict[str, object],
) -> dict[str, dict[str, object]]:
    if heater_frame_df.empty:
        return {}

    regime_metrics = regime_analysis.get("heater_regime_metrics", [])
    metrics_by_heater: dict[str, list[dict[str, object]]] = {}
    for row in regime_metrics:
        heater_id = str(row.get("heater_id", ""))
        metrics_by_heater.setdefault(heater_id, []).append(row)

    payload: dict[str, dict[str, object]] = {}
    for heater_id, frame in heater_frame_df.groupby("heater_id", sort=True):
        heater_number = int(frame["heater_number"].iloc[0])
        heater_record_cols = [
            "time",
            "date",
            "heater_id",
            "heater_number",
            "train",
            "pressure_group",
            "htc",
            "outlet_temp_c",
            "days_online",
            "heater_regime_id",
            "heater_regime_state",
            "heater_regime_threshold",
        ]
        shared_context_cols = ["date", "train", "train_regime_id", "train_context_regime_state", "train_context_regime_threshold"]
        shared_context_cols.extend([col for col in frame.columns if col.startswith("train_context_") and col not in shared_context_cols])
        shared_context_cols.extend([col for col in frame.columns if col.startswith("plant_")])
        summary = {
            "record_count": int(len(frame)),
            "htc_non_null_points": int(frame["htc"].notna().sum()),
            "outlet_temp_non_null_points": int(frame["outlet_temp_c"].notna().sum()),
            "avg_htc": _safe_json_float(frame["htc"].mean()),
            "avg_outlet_temp_c": _safe_json_float(frame["outlet_temp_c"].mean()),
            "avg_days_online": _safe_json_float(frame["days_online"].mean()),
            "plant_avg_liquor_solids_g_l": _safe_json_float(
                frame.get("plant_avg_liquor_solids_g_l", pd.Series(dtype=float)).mean()
            ),
            "plant_avg_liquor_caustic_ratio": _safe_json_float(
                frame.get("plant_avg_liquor_caustic_ratio", pd.Series(dtype=float)).mean()
            ),
            "regime_metric_count": int(len(metrics_by_heater.get(heater_id, []))),
        }
        payload[heater_id] = {
            "heater_id": heater_id,
            "heater_number": heater_number,
            "train": str(frame["train"].iloc[0]),
            "pressure_group": _heater_pressure_group(heater_number),
            "summary": summary,
            "regime_metrics": metrics_by_heater.get(heater_id, []),
            "heater_records": _python_records(frame[heater_record_cols]),
            "shared_daily_context": _python_records(frame[shared_context_cols].drop_duplicates(subset=["date"])),
        }
    return payload


def dump_unit2_acid_json(df: pd.DataFrame, output_filename: str = "cleaned_acid_shot_history_unit2_11_19.json") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / output_filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_python_records(df), f, ensure_ascii=False, indent=2)
    return output_path


def dump_unit2_all_acid_json(df: pd.DataFrame, output_filename: str = "cleaned_acid_shot_history_unit2.json") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / output_filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_python_records(df), f, ensure_ascii=False, indent=2)
    return output_path


def dump_clean_u2_json(df: pd.DataFrame, output_filename: str = "cleaned_u2_pump_flows.json") -> Path:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_PROCESSED_DIR / output_filename
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_python_records(df), f, ensure_ascii=False, indent=2)
    return output_path


def _safe_mpl_setup() -> None:
    cache_dir = DATA_PROCESSED_DIR / ".plot_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))


def _train_mean(df: pd.DataFrame, prefix: str, train: str) -> pd.Series:
    cols = _columns_for_train(df, prefix, train)
    if not cols:
        return pd.Series(index=df.index, dtype=float)
    return df[cols].mean(axis=1, skipna=True)


def _acid_train_series(acid_df: pd.DataFrame, train: str, time_index: pd.Series) -> pd.Series:
    if acid_df.empty or "train" not in acid_df.columns:
        return pd.Series(index=range(len(time_index)), dtype=float)
    if "shot_volume_kl" not in acid_df.columns:
        return pd.Series(index=range(len(time_index)), dtype=float)

    acid = acid_df[acid_df["train"] == train].copy()
    if acid.empty:
        return pd.Series(index=range(len(time_index)), dtype=float)

    acid = acid.dropna(subset=["shot_start_time"]).sort_values("shot_start_time")
    acid_series = acid.set_index("shot_start_time")["shot_volume_kl"].resample("D").sum(min_count=1)

    t = pd.to_datetime(time_index)
    base = pd.Series(index=t, dtype=float)
    aligned = acid_series.reindex(t.dt.floor("D")).values
    base[:] = aligned
    return base.reset_index(drop=True)


def _plot_train_story(
    train: str,
    heater_raw: pd.DataFrame,
    heater_clean: pd.DataFrame,
    u2_raw: pd.DataFrame,
    u2_clean: pd.DataFrame,
    acid_clean: pd.DataFrame,
    output_prefix: str,
) -> Path | None:
    if "Time" not in heater_clean.columns:
        return None

    _safe_mpl_setup()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = heater_clean["Time"]
    raw_out = _train_mean(heater_raw, "OUTLET_TEMP", train)
    clean_out = _train_mean(heater_clean, "OUTLET_TEMP", train)
    raw_htc = _train_mean(heater_raw, "HTC", train)
    clean_htc = _train_mean(heater_clean, "HTC", train)

    if u2_clean.empty:
        raw_east = pd.Series(index=heater_clean.index, dtype=float)
        raw_west = pd.Series(index=heater_clean.index, dtype=float)
        clean_east = pd.Series(index=heater_clean.index, dtype=float)
        clean_west = pd.Series(index=heater_clean.index, dtype=float)
    else:
        join_raw = pd.merge(heater_clean[["Time"]], u2_raw, on="Time", how="left").sort_values("Time").reset_index(drop=True)
        join_clean = pd.merge(heater_clean[["Time"]], u2_clean, on="Time", how="left").sort_values("Time").reset_index(drop=True)
        raw_east = pd.to_numeric(join_raw.get("U2_EAST_PUMP_FLOW"), errors="coerce")
        raw_west = pd.to_numeric(join_raw.get("U2_WEST_PUMP_FLOW"), errors="coerce")
        clean_east = pd.to_numeric(join_clean.get("U2_EAST_PUMP_FLOW"), errors="coerce")
        clean_west = pd.to_numeric(join_clean.get("U2_WEST_PUMP_FLOW"), errors="coerce")

    acid_series = _acid_train_series(acid_clean, train, t)

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(t, raw_out, color="#bdbdbd", linewidth=1.0, label="Raw")
    axes[0].plot(t, clean_out, color="#1f77b4", linewidth=1.5, label="Clean")
    axes[0].set_ylabel("Outlet")
    axes[0].set_title(f"Train {train}: Outlet Temperature (11-19)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper left")

    axes[1].plot(t, raw_htc, color="#bdbdbd", linewidth=1.0, label="Raw")
    axes[1].plot(t, clean_htc, color="#2ca02c", linewidth=1.5, label="Clean")
    axes[1].set_ylabel("HTC")
    axes[1].set_title(f"Train {train}: HTC (11-19)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper left")

    axes[2].plot(t, raw_east, color="#d9d9d9", linewidth=1.0, label="East raw")
    axes[2].plot(t, clean_east, color="#ff7f0e", linewidth=1.5, label="East clean")
    axes[2].plot(t, raw_west, color="#c7c7c7", linewidth=1.0, linestyle="--", label="West raw")
    axes[2].plot(t, clean_west, color="#8c564b", linewidth=1.5, label="West clean")
    axes[2].set_ylabel("Pump flow")
    axes[2].set_title(f"Train {train}: U2 Change Pump Flow")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="upper left")

    axes[3].bar(t, acid_series, width=2.0, color="#9467bd", alpha=0.8)
    axes[3].set_ylabel("Acid kL")
    axes[3].set_title(f"Train {train}: Acid Shot Volume")
    axes[3].grid(alpha=0.25)
    axes[3].set_xlabel("Time")

    out = DATA_PROCESSED_DIR / f"{output_prefix}_story_train_{train}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_filtering_summary(
    heater_summary: dict[str, float | int],
    acid_summary: dict[str, float | int],
    u2_summary: dict[str, float | int],
    output_prefix: str,
) -> Path:
    _safe_mpl_setup()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Heater (HTC+Outlet)", "U2 Pump Flow", "Acid Shot"]
    removed = [
        float(heater_summary.get("changed_fraction", 0.0)),
        float(u2_summary.get("changed_fraction", 0.0)),
        float(acid_summary.get("changed_fraction", 0.0)),
    ]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, removed, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.axhline(0.35, color="#d62728", linestyle="--", linewidth=1.2, label="Harshness threshold (35%)")
    ax.set_ylim(0, max(0.4, max(removed) * 1.3 if removed else 0.4))
    ax.set_ylabel("Changed fraction")
    ax.set_title("Cleaning Leniency Check (Fraction of Values Changed)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right")

    out = DATA_PROCESSED_DIR / f"{output_prefix}_filtering_summary.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def load_cleaned_json_df(filename: str = "cleaned_htc_outlet_11_19.json") -> pd.DataFrame:
    path = DATA_PROCESSED_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def run_default_pipeline(
    filename: str = "HTC Data VALUES.xlsx",
    iqr_multiplier: float = 1.5,
    output_filename: str = "heater_wide_records.json",
    acid_filename: str = "Acid Shot History_2022_backup.xlsm",
    output_bundle_filename: str = "cleaned_data.json",
    max_removed_fraction: float = 0.35,
    u2_filename: str = "U2_1day_average (1).xlsx",
    raw_dir: Path | None = None,
) -> dict[str, object]:
    from . import regime_analysis as ranalysis

    heater_raw_df = load_htc_outlet_heaters_df(filename=filename, raw_dir=raw_dir)
    u2_raw_df = load_u2_daily_pump_flows_df(filename=u2_filename, raw_dir=raw_dir)
    days_online_df = load_days_online_heaters_df(filename=filename, raw_dir=raw_dir)
    process_raw_df = load_process_metrics_df(raw_dir=raw_dir)
    process_daily_df = build_daily_process_metrics_df(process_raw_df)

    heater_clean_df, u2_clean_df, clean_stats = clean_htc_outlet_u2_by_regime(
        heater_df=heater_raw_df,
        u2_df=u2_raw_df,
        # Loosen HTC further to preserve more variability in cleaned traces.
        htc_n_sigma=4.5 + max(0.0, float(iqr_multiplier) - 1.5),
        outlet_n_sigma=4.0 + max(0.0, float(iqr_multiplier) - 1.5),
        u2_n_sigma=4.5 + max(0.0, float(iqr_multiplier) - 1.5),
    )

    merged_heater = pd.merge(heater_clean_df, u2_clean_df, on="Time", how="left")
    merged_heater = pd.merge(merged_heater, days_online_df, on="Time", how="left")
    json_path = dump_clean_heater_json(merged_heater, output_filename=output_filename)
    u2_json_path = dump_clean_u2_json(u2_clean_df)

    acid_raw_df = load_acid_shot_history_df(filename=acid_filename, raw_dir=raw_dir)
    acid_cleaned_df, acid_stats = clean_acid_shot_history_df(acid_raw_df, iqr_multiplier=max(2.5, iqr_multiplier))
    acid_enriched_df = enrich_acid_shot_history_df(acid_cleaned_df)
    acid_unit2_all_df = unit2_acid_shots_df(acid_enriched_df)
    acid_unit2_df = unit2_heater_11_19_acid_shots_df(acid_enriched_df)
    acid_json_path = dump_clean_acid_json(acid_enriched_df)
    acid_unit2_all_json_path = dump_unit2_all_acid_json(acid_unit2_all_df)
    acid_unit2_json_path = dump_unit2_acid_json(acid_unit2_df)
    acid_daily_df = build_daily_acid_summary_df(acid_enriched_df)

    heater_value_cols = _columns_with_prefix(heater_raw_df, "HTC") + _columns_with_prefix(heater_raw_df, "OUTLET_TEMP")
    u2_value_cols = _columns_with_prefix(u2_raw_df, "U2")
    acid_value_cols = [
        c for c in acid_raw_df.columns if c not in {"shot_start_time", "shot_finish_time", "shot", "train"}
    ]

    heater_summary = _build_dataset_summary(heater_raw_df, heater_clean_df, heater_value_cols)
    u2_summary = _build_dataset_summary(u2_raw_df, u2_clean_df, u2_value_cols)
    acid_summary = _build_dataset_summary(acid_raw_df, acid_cleaned_df, acid_value_cols)

    heater_harshness = _harshness_check(heater_raw_df, heater_clean_df, heater_value_cols)
    u2_harshness = _harshness_check(u2_raw_df, u2_clean_df, u2_value_cols)

    plot_paths: list[Path] = []
    for train in TRAINS:
        p = _plot_train_story(
            train=train,
            heater_raw=heater_raw_df,
            heater_clean=heater_clean_df,
            u2_raw=u2_raw_df,
            u2_clean=u2_clean_df,
            acid_clean=acid_enriched_df,
            output_prefix="cleaned_htc_outlet_11_19",
        )
        if p is not None:
            plot_paths.append(p)

    plot_paths.append(_plot_filtering_summary(heater_summary, acid_summary, u2_summary, output_prefix="cleaned_htc_outlet_11_19"))
    train_frames = split_heater_df_by_train(merged_heater)
    regime_analysis = ranalysis.build_heater_regime_analysis(merged_heater)
    regime_paths = ranalysis.write_heater_regime_analysis(regime_analysis)
    heater_frame_df = build_heater_frame_df(
        heater_df=merged_heater,
        process_daily_df=process_daily_df,
        acid_daily_df=acid_daily_df,
    )
    heater_grouped_payload = build_heater_grouped_payload(heater_frame_df, regime_analysis)
    heater_frame_json_path = _write_records_json(_python_records(heater_frame_df), "heater_frame_records.json")
    heater_grouped_json_path = _write_records_json(heater_grouped_payload, "heater_frames_by_heater.json")
    plant_daily_json_path = _write_records_json(_python_records(process_daily_df), "plant_daily_metrics.json")
    bundle = {
        "metadata": {
            "pipeline": "regime_aware_hampel",
            "iqr_multiplier_input": float(iqr_multiplier),
            "heater_source_file": str(_resolve_excel_path(filename, raw_dir=raw_dir).name),
            "u2_source_file": str(_resolve_excel_path(u2_filename, raw_dir=raw_dir).name),
            "acid_source_file": str(_resolve_excel_path(acid_filename, raw_dir=raw_dir).name),
            "si_solids_source_file": str(_resolve_excel_path("Si Solids and MaxHT VALUES.xlsx", raw_dir=raw_dir).name),
            "steam_and_liquor_source_file": str(
                _resolve_excel_path("600kpa and liquor AtoC VALUES.xlsx", raw_dir=raw_dir).name
            ),
            "source_preference": [str(d) for d in _raw_dirs(raw_dir)],
            "heat_exchanger_name_map": HEAT_EXCHANGER_NAME_MAP,
            "heat_exchanger_column_map": HEAT_EXCHANGER_COLUMN_MAP,
            "acid_column_map": ACID_SHOT_COLUMN_MAP,
            "process_metric_column_map": PROCESS_METRIC_COLUMN_MAP,
            "u2_pump_flow_source": {
                "file": str(_resolve_excel_path(u2_filename, raw_dir=raw_dir).name),
                "sheet": "1 Day Average",
                "east_tag": "D2EChg:FCPV",
                "west_tag": "D2WChg:FCPV",
            },
        },
        "stats": {
            "heater": {
                **heater_summary,
                "htc_removed_values": int(clean_stats["htc_removed_values"]),
                "outlet_removed_values": int(clean_stats["outlet_removed_values"]),
                "train_regimes": clean_stats["train_regimes"],
                "smoothing_guard": _smoothing_guard(heater_summary, max_removed_fraction=max_removed_fraction),
                "harshness_check": heater_harshness,
            },
            "u2_daily": {
                **u2_summary,
                "u2_removed_values": int(clean_stats["u2_removed_values"]),
                "u2_flow_regimes": clean_stats["u2_flow_regimes"],
                "smoothing_guard": _smoothing_guard(u2_summary, max_removed_fraction=max_removed_fraction),
                "harshness_check": u2_harshness,
            },
            "acid_shot": {
                **acid_summary,
                **acid_stats,
                "unit2_rows": int(len(acid_unit2_all_df)),
                "unit2_heater_11_19_rows": int(len(acid_unit2_df)),
                "smoothing_guard": _smoothing_guard(acid_summary, max_removed_fraction=max_removed_fraction),
            },
            "process_daily": {
                "raw_rows": int(len(process_raw_df)),
                "daily_rows": int(len(process_daily_df)),
                "metrics": [f"plant_{spec['column']}" for spec in PROCESS_METRIC_SPECS],
            },
            "heater_frame": {
                "rows": int(len(heater_frame_df)),
                "heaters": int(heater_frame_df["heater_id"].nunique()) if not heater_frame_df.empty else 0,
            },
        },
        "story": {
            "summary": "Cleaning is regime-aware with Hampel spike replacement and outputs are reframed around heater-centric records.",
            "notes": [
                "Outlet filtering runs per train operating window (on/off regimes).",
                "U2 pump-flow filtering runs per pump-state regime and leaves transition windows untouched.",
                "HTC/Outlet/U2 use rolling-median + MAD (Hampel), not global IQR.",
                "Liquor solids, liquor caustic ratio, liquor A/C, MaxHT, and 600 kPa metrics are aggregated to daily averages before joining onto heater records.",
                "The heater frame is stored both as a flat JSON dataframe and as a grouped-by-heater JSON payload.",
            ],
        },
        "datasets": {
            "heater_records": _python_records(merged_heater),
            "acid_shot_records": _python_records(acid_enriched_df),
            "acid_shot_unit2_records": _python_records(acid_unit2_all_df),
            "acid_shot_unit2_11_19_records": _python_records(acid_unit2_df),
            "u2_daily_records": _python_records(u2_clean_df),
            "days_online_records": _python_records(days_online_df),
            "heater_records_by_train": {train: _python_records(frame) for train, frame in train_frames.items()},
            "plant_daily_records": _python_records(process_daily_df),
            "acid_daily_records": _python_records(acid_daily_df),
            "heater_frame_records": _python_records(heater_frame_df),
            "heater_frames_by_heater": heater_grouped_payload,
        },
        "analysis": {
            "heater_regime_decay": regime_analysis,
            "heater_regime_plot_paths": [],
            "heater_regime_plot_index": {},
        },
    }

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = DATA_PROCESSED_DIR / output_bundle_filename
    with bundle_path.open("w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    return {
        "filename": str(_resolve_excel_path(filename, raw_dir=raw_dir).name),
        "heater_slots": len(TARGET_HEATER_IDS),
        "rows_before": len(heater_raw_df),
        "rows_removed": 0,
        "rows_kept": len(heater_clean_df),
        "htc_removed_values": int(clean_stats["htc_removed_values"]),
        "outlet_removed_values": int(clean_stats["outlet_removed_values"]),
        "u2_removed_values": int(clean_stats["u2_removed_values"]),
        "train_regimes": clean_stats["train_regimes"],
        "train_frames": train_frames,
        "json_path": json_path,
        "u2_json_path": u2_json_path,
        "acid_json_path": acid_json_path,
        "acid_unit2_all_json_path": acid_unit2_all_json_path,
        "acid_unit2_json_path": acid_unit2_json_path,
        "bundle_json_path": bundle_path,
        "heater_frame_json_path": heater_frame_json_path,
        "heater_grouped_json_path": heater_grouped_json_path,
        "plant_daily_json_path": plant_daily_json_path,
        "regime_analysis_json_path": regime_paths.json_path,
        "regime_analysis_csv_path": regime_paths.csv_path,
        "acid_rows_before": len(acid_raw_df),
        "acid_rows_kept": len(acid_enriched_df),
        "acid_unit2_all_rows": len(acid_unit2_all_df),
        "acid_unit2_rows": len(acid_unit2_df),
        "acid_removed_values": int(acid_stats["acid_removed_values"]),
        "heater_smoothing_guard": _smoothing_guard(heater_summary, max_removed_fraction=max_removed_fraction),
        "u2_smoothing_guard": _smoothing_guard(u2_summary, max_removed_fraction=max_removed_fraction),
        "acid_smoothing_guard": _smoothing_guard(acid_summary, max_removed_fraction=max_removed_fraction),
        "plot_paths": plot_paths,
    }
