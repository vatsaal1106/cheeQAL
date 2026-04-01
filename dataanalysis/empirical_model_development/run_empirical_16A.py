"""Empirical modeling for train-A heaters 11A-19A.

This script builds heater-specific linear models for:
1) HTC start value at the beginning of each on-regime
2) Time-varying daily HTC slope within each regime

It also transfers the 16A model coefficients to the other train-A heaters
to assess cross-heater transferability.

Outputs:
- per-heater fitted dataset csv files
- per-heater summary text files
- parameter tables across heaters
- feature screening / recommendation tables
- combined HTC start/decay plots for fitted and transferability runs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Ensure src is importable
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from alumina_optimisation.data_structs import get_train_df


HEATER_IDS = [f"{heater}A" for heater in range(11, 20)]
ACID_LOOKBACK_DAYS = 30.0
PLOT_START_DATE = pd.Timestamp("2025-01-01")
LEGACY_START_FEATURES = [
    "combined_pump_flow_per_train",
    "plant_avg_liquor_solids_g_l",
    "shot_volume_kl",
    "acid_shot_concentration_t_per_kl",
    "outlet_temp_start_value",
]
START_FEATURES = LEGACY_START_FEATURES + [
    "acid_shot_count_lookback",
    "mean_acid_shot_temp_c_lookback",
    "mean_acid_mixing_time_h_lookback",
    "days_since_last_acid_shot",
]
LEGACY_AVG_SLOPE_FEATURES = [
    "maxht_dose",
    "combined_pump_flow_per_train",
    "plant_avg_liquor_solids_g_l",
    "outlet_temp_start_value",
    "plant_avg_liquor_to_silica_ratio",
]
AVG_SLOPE_FEATURES = LEGACY_AVG_SLOPE_FEATURES + [
    "plant_avg_liquor_caustic_ratio",
    "acid_shot_count_lookback",
    "acid_shot_volume_kl_lookback",
]
LEGACY_SLOPE_FEATURES = LEGACY_AVG_SLOPE_FEATURES.copy()
SLOPE_FEATURES = AVG_SLOPE_FEATURES.copy()

MECHANISTIC_EXPLANATIONS = {
    "combined_pump_flow_per_train": "Pump flow changes residence time and hydraulic loading, so it can shift both scale removal effectiveness and how quickly HTC deteriorates again.",
    "plant_avg_liquor_solids_g_l": "Higher liquor solids increase slurry burden and can promote fouling or change thermal resistance across the heater surface.",
    "shot_volume_kl": "Shot volume is a proxy for how much acid was delivered, which should influence how much scale is dissolved and the recovered start HTC.",
    "acid_shot_concentration_t_per_kl": "Acid concentration controls chemical strength, so it affects the aggressiveness of scale removal during the most recent clean.",
    "outlet_temp_start_value": "Outlet temperature reflects thermal state and operating severity at regime start, making it a useful indicator of initial HTC conditions.",
    "acid_shot_count_lookback": "Repeated recent acid shots indicate intensified maintenance activity and cumulative recent cleaning history that may reset HTC behaviour.",
    "mean_acid_shot_temp_c_lookback": "Acid temperature influences reaction kinetics, so hotter shots can plausibly improve descaling effectiveness and lift start HTC.",
    "mean_acid_mixing_time_h_lookback": "Mixing time affects acid conditioning and contact quality, which can change how uniformly and effectively scale is removed.",
    "days_since_last_acid_shot": "The longer since the last shot, the more opportunity there has been for scale regrowth, so it is a direct ageing variable for both start HTC and decay.",
    "maxht_dose": "MaxHT dose changes chemical treatment intensity and should affect the rate at which fouling builds back during operation.",
    "plant_avg_liquor_to_silica_ratio": "Liquor-to-silica ratio is a chemistry indicator tied to scaling tendency, so it is mechanistically relevant to decay behaviour.",
    "plant_avg_liquor_caustic_ratio": "Caustic ratio reflects liquor chemistry and supersaturation conditions that influence precipitation and fouling propensity.",
    "acid_shot_volume_kl_lookback": "Recent cumulative acid volume captures total recent cleaning effort rather than just the latest shot size.",
    "mean_shot_duration_h_lookback": "Shot duration affects acid exposure time and therefore the extent and uniformity of recent cleaning.",
    "outlet_temp_current_value": "Current outlet temperature represents momentary thermal load inside a regime and can shift the instantaneous decay rate.",
}


def _load_u2_daily_pump_flows_df(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "U2_1day_average (1).xlsx"
    if not path.exists():
        raise FileNotFoundError(f"U2 pump flow file not found: {path}")

    raw = pd.read_excel(path, sheet_name="1 Day Average", header=None, usecols=range(0, 14), engine="openpyxl")
    row0 = raw.iloc[0].astype(str).fillna("").str.strip()
    row2 = raw.iloc[2].astype(str).fillna("").str.strip()

    date_idx = next((int(i) for i, v in row2.items() if str(v).strip().lower() == "date"), None)
    if date_idx is None:
        date_idx = next((int(i) for i, v in row0.items() if str(v).strip().lower() == "date"), None)
    if date_idx is None:
        date_idx = next(
            (
                int(i)
                for i, v in row2.items()
                if "date" in str(v).strip().lower() and "interval" not in str(v).strip().lower()
            ),
            None,
        )
    if date_idx is None:
        date_idx = next(
            (
                int(i)
                for i, v in row0.items()
                if "date" in str(v).strip().lower() and "interval" not in str(v).strip().lower()
            ),
            None,
        )
    if date_idx is None:
        raise ValueError("Could not locate the timestamp column in U2 workbook")

    flow_tags = {
        "U2_EAST_PUMP_FLOW": "D2EChg:FCPV",
        "U2_WEST_PUMP_FLOW": "D2WChg:FCPV",
    }
    flow_idx: dict[str, int] = {}
    for column_name, tag in flow_tags.items():
        idx = next((int(i) for i, value in row0.items() if str(value).strip() == tag), None)
        if idx is not None:
            flow_idx[column_name] = idx

    if "U2_EAST_PUMP_FLOW" not in flow_idx:
        raise ValueError("Missing required U2_EAST_PUMP_FLOW channel in U2 workbook")

    if "U2_WEST_PUMP_FLOW" not in flow_idx:
        print("WARNING: U2_WEST_PUMP_FLOW not found; combined flow will fall back to east/2")

    keep_cols = [date_idx] + [flow_idx[c] for c in flow_idx]
    df = raw.iloc[3:, keep_cols].copy()
    df.columns = ["Time"] + list(flow_idx.keys())
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    for col in [c for c in flow_tags if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "U2_WEST_PUMP_FLOW" in df.columns:
        df["combined_pump_flow_per_train"] = (df["U2_EAST_PUMP_FLOW"] + df["U2_WEST_PUMP_FLOW"]) / 2.0
    else:
        df["combined_pump_flow_per_train"] = df["U2_EAST_PUMP_FLOW"] / 2.0
    return df


def _nearest_value_at_or_before(ts: pd.Series, x: pd.Series, t: pd.Timestamp):
    mask = ts <= t
    if not mask.any():
        return np.nan
    return x.loc[mask].iloc[-1]


def _load_si_maxht(raw_dir: Path) -> pd.DataFrame:
    path = raw_dir / "Si Solids and MaxHT VALUES.xlsx"
    if not path.exists():
        raise FileNotFoundError(path)

    raw = pd.read_excel(path, sheet_name=0, header=None)
    dates = pd.to_datetime(raw.iloc[2:, 6], errors="coerce").ffill()
    ratio_dates = pd.to_datetime(raw.iloc[2:, 2], errors="coerce").ffill()

    out = pd.DataFrame(
        {
            "time": dates,
            "plant_avg_liquor_solids_g_l": pd.to_numeric(raw.iloc[2:, 7], errors="coerce"),
            "maxht_dose": pd.to_numeric(raw.iloc[2:, 8], errors="coerce"),
        }
    )
    out = out.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    out["time"] = pd.to_datetime(out["time"])

    ratio = pd.DataFrame(
        {
            "time": ratio_dates,
            "plant_avg_liquor_to_silica_ratio": pd.to_numeric(raw.iloc[2:, 3], errors="coerce"),
        }
    )
    ratio = ratio.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    ratio["time"] = pd.to_datetime(ratio["time"])

    out = pd.merge_asof(
        out.sort_values("time"),
        ratio.sort_values("time"),
        on="time",
        direction="backward",
    )
    return out


def _load_shared_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_processed_dir = PROJECT_ROOT / "data" / "processed"
    raw_dir = PROJECT_ROOT / "rawdata"

    regime_metrics_path = data_processed_dir / "heater_regime_metrics.csv"
    regime_json_path = data_processed_dir / "heater_regime_analysis.json"
    acid_json_path = data_processed_dir / "cleaned_acid_shot_history.json"

    if regime_metrics_path.exists():
        regimes = pd.read_csv(regime_metrics_path, parse_dates=["start_time", "stop_time"])
    elif regime_json_path.exists():
        regime_records = json.loads(regime_json_path.read_text(encoding="utf-8")).get("heater_regime_metrics", [])
        regimes = pd.DataFrame(regime_records)
        if not regimes.empty:
            for col in ["start_time", "stop_time"]:
                if col in regimes.columns:
                    regimes[col] = pd.to_datetime(regimes[col], errors="coerce")
    else:
        raise FileNotFoundError(
            "Missing processed regime-analysis input.\n"
            f"Expected either:\n - {regime_metrics_path}\n - {regime_json_path}\n\n"
            "This file is generated by the upstream data-cleaning/regime-analysis pipeline.\n"
            "From the repository README, the expected generated outputs live under data/processed/.\n"
            "You likely need to run the cleaned-data + regime-analysis pipeline first so that\n"
            "`heater_regime_analysis.json` and/or `heater_regime_metrics.csv` are created."
        )
    if not acid_json_path.exists():
        raise FileNotFoundError(
            "Missing processed acid-shot input.\n"
            f"Expected: {acid_json_path}\n\n"
            "This is another generated file from the upstream cleaning pipeline."
        )
    u2_df = _load_u2_daily_pump_flows_df(raw_dir=raw_dir)
    si_maxht = _load_si_maxht(raw_dir=raw_dir)
    acid_df = pd.read_json(acid_json_path)
    if "shot_start_time" in acid_df.columns:
        acid_df["shot_start_time"] = pd.to_datetime(acid_df["shot_start_time"], errors="coerce")
    return regimes, u2_df, si_maxht, acid_df


def _assign_regime_features(
    regimes: pd.DataFrame,
    u2: pd.DataFrame,
    si_maxht: pd.DataFrame,
    acid: pd.DataFrame,
    process_context: pd.DataFrame,
) -> pd.DataFrame:
    flow_ts = pd.to_datetime(u2["Time"])
    flow_vals = pd.to_numeric(u2.get("combined_pump_flow_per_train", pd.Series(dtype=float)), errors="coerce")

    si_ts = pd.to_datetime(si_maxht["time"])
    liquor_vals = pd.to_numeric(si_maxht["plant_avg_liquor_solids_g_l"], errors="coerce")
    maxht_vals = pd.to_numeric(si_maxht["maxht_dose"], errors="coerce")
    silica_ratio_vals = pd.to_numeric(si_maxht["plant_avg_liquor_to_silica_ratio"], errors="coerce")
    process_ts = pd.to_datetime(process_context.get("Time", pd.Series(dtype="datetime64[ns]")))
    caustic_ratio_vals = pd.to_numeric(
        process_context.get("plant_avg_liquor_caustic_ratio", pd.Series(dtype=float)),
        errors="coerce",
    )

    regs: list[dict[str, object]] = []
    for _, row in regimes.iterrows():
        start = pd.to_datetime(row["start_time"])
        if pd.isna(start) or not bool(row.get("is_on", False)):
            continue

        combined_flow = _nearest_value_at_or_before(flow_ts, flow_vals, start)
        liquor = _nearest_value_at_or_before(si_ts, liquor_vals, start)
        maxht = _nearest_value_at_or_before(si_ts, maxht_vals, start)
        silica_ratio = _nearest_value_at_or_before(si_ts, silica_ratio_vals, start)
        caustic_ratio = _nearest_value_at_or_before(process_ts, caustic_ratio_vals, start)

        latest_shot = _latest_prior_shot(acid, row.get("train"), start)
        shot_volume, acid_shot_concentration = _acid_shot_features_from_row(latest_shot)
        acid_context = _recent_acid_features(acid, row.get("train"), start)

        regs.append(
            {
                "train": row.get("train"),
                "heater_id": row.get("heater_id"),
                "regime_id": row.get("heater_regime_id"),
                "start_time": start,
                "stop_time": pd.to_datetime(row.get("stop_time")),
                "elapsed_days": pd.to_numeric(row.get("elapsed_days"), errors="coerce"),
                "htc_start_value": pd.to_numeric(row.get("htc_start_value"), errors="coerce"),
                "htc_max_value": pd.to_numeric(row.get("htc_max_value"), errors="coerce"),
                "htc_linear_slope_per_day": pd.to_numeric(row.get("htc_linear_slope_per_day"), errors="coerce"),
                "htc_linear_decay_rate_per_day": pd.to_numeric(
                    row.get("htc_linear_decay_rate_per_day"),
                    errors="coerce",
                ),
                "outlet_temp_start_value": pd.to_numeric(row.get("outlet_temp_start_value"), errors="coerce"),
                "combined_pump_flow_per_train": combined_flow,
                "plant_avg_liquor_solids_g_l": liquor,
                "maxht_dose": maxht,
                "plant_avg_liquor_to_silica_ratio": silica_ratio,
                "plant_avg_liquor_caustic_ratio": caustic_ratio,
                "shot_volume_kl": shot_volume,
                "acid_shot_concentration_t_per_kl": acid_shot_concentration,
                **acid_context,
            }
        )

    return pd.DataFrame(regs)


def _latest_prior_shot(acid: pd.DataFrame, train: str | None, t: pd.Timestamp) -> pd.Series | None:
    if acid.empty or pd.isna(t):
        return None
    if "train" in acid.columns and train is not None:
        shot_candidates = acid.loc[acid["train"] == train, :].copy()
    else:
        shot_candidates = acid.copy()
    if shot_candidates.empty:
        return None
    shot_candidates = shot_candidates.loc[shot_candidates["shot_start_time"] <= t]
    shot_candidates = shot_candidates.sort_values("shot_start_time")
    if shot_candidates.empty:
        return None
    return shot_candidates.iloc[-1]


def _prepare_acid_history(acid_df: pd.DataFrame) -> pd.DataFrame:
    acid = acid_df.copy()
    if acid.empty:
        return acid
    if "shot_start_time" in acid.columns:
        acid["shot_start_time"] = pd.to_datetime(acid["shot_start_time"], errors="coerce")
    if "shot_finish_time" in acid.columns:
        acid["shot_finish_time"] = pd.to_datetime(acid["shot_finish_time"], errors="coerce")
    if "train" not in acid.columns:
        acid["train"] = acid.get("shot", pd.Series(dtype=str)).astype(str).str.strip().str[0].str.upper()
    numeric_cols = [
        "shot_volume_kl",
        "acid_mixing_time_h",
        "shot_duration_h",
        "start_strength_t_per_kl",
        "finish_strength_t_per_kl",
        "mean_acid_shot_temp_c",
    ]
    for col in numeric_cols:
        if col in acid.columns:
            acid[col] = pd.to_numeric(acid[col], errors="coerce")
    return acid.dropna(subset=["shot_start_time"]).sort_values("shot_start_time").reset_index(drop=True)


def _acid_shot_features_from_row(latest_shot: pd.Series | None) -> tuple[float, float]:
    if latest_shot is None:
        return np.nan, np.nan
    shot_volume = pd.to_numeric(latest_shot.get("shot_volume_kl", np.nan), errors="coerce")
    acid_strengths = pd.to_numeric(
        pd.Series(
            [
                latest_shot.get("start_strength_t_per_kl", np.nan),
                latest_shot.get("finish_strength_t_per_kl", np.nan),
            ]
        ),
        errors="coerce",
    ).dropna()
    acid_shot_concentration = float(acid_strengths.mean()) if not acid_strengths.empty else np.nan
    return shot_volume, acid_shot_concentration


def _recent_acid_features(
    acid: pd.DataFrame,
    train: str | None,
    t: pd.Timestamp,
    lookback_days: float = ACID_LOOKBACK_DAYS,
) -> dict[str, float]:
    defaults = {
        "acid_shot_count_lookback": 0.0,
        "acid_shot_volume_kl_lookback": 0.0,
        "mean_acid_shot_temp_c_lookback": np.nan,
        "mean_acid_mixing_time_h_lookback": np.nan,
        "mean_shot_duration_h_lookback": np.nan,
        "days_since_last_acid_shot": np.nan,
    }
    if acid.empty or pd.isna(t):
        return defaults

    if "train" in acid.columns and train is not None:
        shots = acid.loc[acid["train"].astype(str).str.upper() == str(train).upper()].copy()
    else:
        shots = acid.copy()
    if shots.empty:
        return defaults

    shots = shots.loc[shots["shot_start_time"] <= t].sort_values("shot_start_time")
    if shots.empty:
        return defaults

    latest = shots.iloc[-1]
    latest_time = pd.to_datetime(latest.get("shot_start_time"), errors="coerce")
    if pd.notna(latest_time):
        defaults["days_since_last_acid_shot"] = (t - latest_time).total_seconds() / 86400.0

    lookback_start = t - pd.Timedelta(days=float(lookback_days))
    recent = shots.loc[shots["shot_start_time"] >= lookback_start].copy()
    defaults["acid_shot_count_lookback"] = float(len(recent))
    if not recent.empty:
        defaults["acid_shot_volume_kl_lookback"] = float(pd.to_numeric(recent.get("shot_volume_kl"), errors="coerce").sum())
        for src, dst in [
            ("mean_acid_shot_temp_c", "mean_acid_shot_temp_c_lookback"),
            ("acid_mixing_time_h", "mean_acid_mixing_time_h_lookback"),
            ("shot_duration_h", "mean_shot_duration_h_lookback"),
        ]:
            if src in recent.columns:
                recent_mean = pd.to_numeric(recent[src], errors="coerce").mean()
                if pd.notna(recent_mean):
                    defaults[dst] = float(recent_mean)

    fallback_map = {
        "mean_acid_shot_temp_c_lookback": "mean_acid_shot_temp_c",
        "mean_acid_mixing_time_h_lookback": "acid_mixing_time_h",
        "mean_shot_duration_h_lookback": "shot_duration_h",
    }
    for feature_name, source_col in fallback_map.items():
        if pd.isna(defaults[feature_name]) and source_col in latest.index:
            fallback_value = pd.to_numeric(pd.Series([latest.get(source_col)]), errors="coerce").iloc[0]
            if pd.notna(fallback_value):
                defaults[feature_name] = float(fallback_value)
    return defaults


def _refine_actual_start_from_timeseries(model_df: pd.DataFrame, heater_ts: pd.DataFrame, heater_id: str) -> pd.DataFrame:
    htc_col = f"HTC_{heater_id}"
    if htc_col not in heater_ts.columns:
        raise ValueError(f"Missing {htc_col} in train dataframe")

    heater_work = heater_ts[["Time", htc_col]].copy()
    heater_work["Time"] = pd.to_datetime(heater_work["Time"], errors="coerce")
    heater_work[htc_col] = pd.to_numeric(heater_work[htc_col], errors="coerce")
    heater_work = heater_work.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    def choose_start_value(subset: pd.DataFrame) -> tuple[pd.Timestamp | pd.NaT, float]:
        valid = subset.loc[subset[htc_col].notna() & (subset[htc_col] > 0)].copy()
        if valid.empty:
            return pd.NaT, float("nan")

        values = pd.to_numeric(valid[htc_col], errors="coerce")
        threshold = float(values.quantile(0.60)) if len(values) >= 3 else float(values.iloc[0])
        stable = valid.loc[pd.to_numeric(valid[htc_col], errors="coerce") >= threshold].copy()
        chosen = stable.iloc[0] if not stable.empty else valid.iloc[0]
        return pd.to_datetime(chosen["Time"], errors="coerce"), float(chosen[htc_col])

    refined_rows: list[dict[str, object]] = []
    for _, row in model_df.iterrows():
        start_time = pd.to_datetime(row["start_time"], errors="coerce")
        stop_time = pd.to_datetime(row["stop_time"], errors="coerce")
        elapsed_days = pd.to_numeric(row.get("elapsed_days"), errors="coerce")

        start_window_days = 3.0
        if pd.notna(elapsed_days):
            start_window_days = max(3.0, min(7.0, float(elapsed_days) * 0.25))
        window_stop = stop_time if pd.isna(start_time) or pd.isna(stop_time) else min(
            stop_time,
            start_time + pd.Timedelta(days=start_window_days),
        )

        if pd.isna(start_time) or pd.isna(window_stop):
            subset = pd.DataFrame(columns=heater_work.columns)
        else:
            subset = heater_work.loc[
                (heater_work["Time"] >= start_time) & (heater_work["Time"] <= window_stop),
                ["Time", htc_col],
            ].copy()

        actual_start_time, actual_start_value = choose_start_value(subset)
        if pd.isna(actual_start_time) or pd.isna(actual_start_value):
            full_regime = pd.DataFrame(columns=heater_work.columns)
            if not pd.isna(start_time) and not pd.isna(stop_time):
                full_regime = heater_work.loc[
                    (heater_work["Time"] >= start_time) & (heater_work["Time"] <= stop_time),
                    ["Time", htc_col],
                ].copy()
            actual_start_time, actual_start_value = choose_start_value(full_regime)

        if pd.isna(actual_start_time) or pd.isna(actual_start_value):
            actual_start_time = start_time
            actual_start_value = pd.to_numeric(row.get("htc_start_value"), errors="coerce")

        updated = row.to_dict()
        updated["actual_start_time"] = actual_start_time
        updated["actual_start_value"] = actual_start_value
        refined_rows.append(updated)

    return pd.DataFrame(refined_rows)


def _build_time_varying_slope_dataset(
    regime_df: pd.DataFrame,
    heater_ts: pd.DataFrame,
    heater_id: str,
    u2_df: pd.DataFrame,
    si_maxht: pd.DataFrame,
    acid_df: pd.DataFrame,
    process_context: pd.DataFrame,
    smoothing_window_days: int = 1,
) -> pd.DataFrame:
    htc_col = f"HTC_{heater_id}"
    outlet_col = f"OUTLET_TEMP_{heater_id}"
    required_cols = ["Time", htc_col, outlet_col]
    missing = [col for col in required_cols if col not in heater_ts.columns]
    if missing:
        raise ValueError(f"Missing required heater columns for {heater_id}: {missing}")

    heater_work = heater_ts[required_cols].copy()
    heater_work["Time"] = pd.to_datetime(heater_work["Time"], errors="coerce")
    heater_work[htc_col] = pd.to_numeric(heater_work[htc_col], errors="coerce")
    heater_work[outlet_col] = pd.to_numeric(heater_work[outlet_col], errors="coerce")
    heater_work = heater_work.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    u2_work = u2_df[["Time", "combined_pump_flow_per_train"]].copy()
    u2_work["Time"] = pd.to_datetime(u2_work["Time"], errors="coerce")
    u2_work["combined_pump_flow_per_train"] = pd.to_numeric(u2_work["combined_pump_flow_per_train"], errors="coerce")
    u2_work = u2_work.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    si_cols = [
        "time",
        "plant_avg_liquor_solids_g_l",
        "maxht_dose",
        "plant_avg_liquor_to_silica_ratio",
    ]
    si_work = si_maxht[si_cols].copy()
    si_work["time"] = pd.to_datetime(si_work["time"], errors="coerce")
    for col in si_cols[1:]:
        si_work[col] = pd.to_numeric(si_work[col], errors="coerce")
    si_work = si_work.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    process_work = process_context[["Time", "plant_avg_liquor_caustic_ratio"]].copy()
    process_work["Time"] = pd.to_datetime(process_work["Time"], errors="coerce")
    process_work["plant_avg_liquor_caustic_ratio"] = pd.to_numeric(
        process_work["plant_avg_liquor_caustic_ratio"],
        errors="coerce",
    )
    process_work = process_work.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    out_rows: list[pd.DataFrame] = []
    for _, regime_row in regime_df.iterrows():
        regime_start = pd.to_datetime(regime_row.get("actual_start_time"), errors="coerce")
        regime_stop = pd.to_datetime(regime_row.get("stop_time"), errors="coerce")
        if pd.isna(regime_start) or pd.isna(regime_stop):
            continue

        regime_slice = heater_work.loc[
            (heater_work["Time"] >= regime_start) & (heater_work["Time"] <= regime_stop),
            ["Time", htc_col, outlet_col],
        ].copy()
        if len(regime_slice) < 2:
            continue

        if int(smoothing_window_days) > 1:
            regime_slice["htc_for_slope"] = (
                pd.to_numeric(regime_slice[htc_col], errors="coerce")
                .rolling(window=int(smoothing_window_days), min_periods=1)
                .mean()
            )
        else:
            regime_slice["htc_for_slope"] = pd.to_numeric(regime_slice[htc_col], errors="coerce")

        regime_slice["next_time"] = regime_slice["Time"].shift(-1)
        regime_slice["next_htc"] = regime_slice[htc_col].shift(-1)
        regime_slice["next_htc_for_slope"] = regime_slice["htc_for_slope"].shift(-1)
        regime_slice["dt_days"] = (
            pd.to_datetime(regime_slice["next_time"], errors="coerce")
            - pd.to_datetime(regime_slice["Time"], errors="coerce")
        ).dt.total_seconds() / 86400.0
        regime_slice["linear_slope_target"] = (
            regime_slice["next_htc_for_slope"] - regime_slice["htc_for_slope"]
        ) / regime_slice["dt_days"]
        regime_slice = regime_slice.dropna(
            subset=[
                "next_time",
                "next_htc",
                "next_htc_for_slope",
                "dt_days",
                "linear_slope_target",
            ]
        )
        regime_slice = regime_slice.loc[
            (regime_slice["dt_days"] > 0)
            & regime_slice["htc_for_slope"].gt(0)
            & regime_slice["next_htc_for_slope"].gt(0)
        ].copy()
        if regime_slice.empty:
            continue

        regime_slice = pd.merge_asof(
            regime_slice.sort_values("Time"),
            u2_work.sort_values("Time"),
            on="Time",
            direction="backward",
        )
        regime_slice = pd.merge_asof(
            regime_slice.sort_values("Time"),
            si_work.sort_values("time"),
            left_on="Time",
            right_on="time",
            direction="backward",
        )
        regime_slice = pd.merge_asof(
            regime_slice.sort_values("Time"),
            process_work.sort_values("Time"),
            on="Time",
            direction="backward",
        )
        regime_slice["heater_id"] = heater_id
        regime_slice["regime_id"] = regime_row.get("regime_id")
        regime_slice["start_time"] = pd.to_datetime(regime_row.get("start_time"), errors="coerce")
        regime_slice["actual_start_time"] = regime_start
        regime_slice["stop_time"] = regime_stop
        regime_slice["actual_start_value"] = pd.to_numeric(regime_row.get("actual_start_value"), errors="coerce")
        regime_slice["outlet_temp_current_value"] = pd.to_numeric(regime_slice[outlet_col], errors="coerce")
        regime_slice["outlet_temp_start_value"] = pd.to_numeric(regime_row.get("outlet_temp_start_value"), errors="coerce")
        regime_slice["htc_current_value"] = pd.to_numeric(regime_slice[htc_col], errors="coerce")
        regime_slice["smoothing_window_days"] = int(smoothing_window_days)
        acid_context_rows = []
        for _, slope_row in regime_slice.iterrows():
            acid_context_rows.append(
                _recent_acid_features(
                    acid_df,
                    regime_row.get("train"),
                    pd.to_datetime(slope_row.get("Time"), errors="coerce"),
                )
            )
        acid_context_df = pd.DataFrame(acid_context_rows)
        regime_slice = pd.concat([regime_slice.reset_index(drop=True), acid_context_df.reset_index(drop=True)], axis=1)
        out_rows.append(regime_slice)

    if not out_rows:
        return pd.DataFrame()

    slope_df = pd.concat(out_rows, ignore_index=True)
    slope_df["observed_decay_slope_per_day"] = slope_df["linear_slope_target"].clip(upper=0.0)
    slope_df["observed_decay_rate_per_day"] = (-slope_df["observed_decay_slope_per_day"]).clip(lower=0.0)
    slope_df = slope_df.dropna(
        subset=[
            "combined_pump_flow_per_train",
            "plant_avg_liquor_solids_g_l",
            "maxht_dose",
            "outlet_temp_start_value",
            "plant_avg_liquor_to_silica_ratio",
            "linear_slope_target",
        ]
    ).reset_index(drop=True)
    return slope_df


def _prepare_heater_dataset(
    heater_id: str,
    regimes: pd.DataFrame,
    u2_df: pd.DataFrame,
    si_maxht: pd.DataFrame,
    acid_df: pd.DataFrame,
    heater_ts: pd.DataFrame,
    process_context: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    heater_regimes = regimes[(regimes["heater_id"] == heater_id) & (regimes["is_on"] == True)].copy()
    if heater_regimes.empty:
        raise ValueError(f"No on-regimes found for heater {heater_id}")

    regime_df = _assign_regime_features(heater_regimes, u2_df, si_maxht, acid_df, process_context)
    regime_df = _refine_actual_start_from_timeseries(regime_df, heater_ts, heater_id)
    regime_df["avg_linear_slope_target"] = pd.to_numeric(regime_df["htc_linear_slope_per_day"], errors="coerce")
    regime_df["avg_observed_decay_slope_per_day"] = regime_df["avg_linear_slope_target"].clip(upper=0.0)
    regime_df["avg_observed_decay_rate_per_day"] = (-regime_df["avg_observed_decay_slope_per_day"]).clip(lower=0.0)

    regime_df = regime_df.dropna(
        subset=[
            "actual_start_value",
            "combined_pump_flow_per_train",
            "plant_avg_liquor_solids_g_l",
            "outlet_temp_start_value",
            "avg_linear_slope_target",
        ]
    ).reset_index(drop=True)
    if regime_df.empty:
        raise ValueError(f"No valid feature rows for heater {heater_id}")
    slope_df = _build_time_varying_slope_dataset(
        regime_df,
        heater_ts,
        heater_id,
        u2_df,
        si_maxht,
        acid_df,
        process_context,
    )
    if slope_df.empty:
        raise ValueError(f"No valid dynamic slope rows for heater {heater_id}")
    return regime_df, slope_df


def _fit_ols(df: pd.DataFrame, features: Iterable[str], target: str):
    x = df[list(features)]
    y = df[target]
    return sm.OLS(y, sm.add_constant(x), missing="drop").fit()


def _fit_ols_on_complete_cases(df: pd.DataFrame, features: Iterable[str], target: str):
    cols = list(dict.fromkeys([target, *list(features)]))
    work = df[cols].copy()
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    if len(work) <= len(list(features)) + 1:
        raise ValueError(f"Not enough complete-case observations to fit {target} with features {list(features)}")
    return _fit_ols(work, features, target), work


def _screen_optional_features(
    df: pd.DataFrame,
    target: str,
    base_features: Iterable[str],
    expanded_features: Iterable[str],
) -> tuple[list[str], pd.DataFrame]:
    base = list(base_features)
    optional = [feature for feature in expanded_features if feature not in base]
    base_model, base_df = _fit_ols_on_complete_cases(df, base, target)
    screening_rows: list[dict[str, float | str | bool]] = []
    for feature in optional:
        cols = list(dict.fromkeys([target, *base, feature]))
        work = df[cols].copy().replace([np.inf, -np.inf], np.nan).dropna()
        if len(work) <= len(base) + 1:
            screening_rows.append(
                {
                    "feature": feature,
                    "screen_delta_r_squared": np.nan,
                    "screen_delta_adj_r_squared": np.nan,
                    "screen_delta_aic": np.nan,
                    "screen_p_value": np.nan,
                    "screen_recommended": False,
                    "mechanistic_rationale": MECHANISTIC_EXPLANATIONS.get(feature, ""),
                }
            )
            continue
        base_same = _fit_ols(work, base, target)
        aug = _fit_ols(work, [*base, feature], target)
        screening_rows.append(
            {
                "feature": feature,
                "screen_delta_r_squared": float(aug.rsquared - base_same.rsquared),
                "screen_delta_adj_r_squared": float(aug.rsquared_adj - base_same.rsquared_adj),
                "screen_delta_aic": float(base_same.aic - aug.aic),
                "screen_p_value": float(aug.pvalues.get(feature, np.nan)),
                "screen_recommended": bool((aug.rsquared_adj > base_same.rsquared_adj) or (float(aug.pvalues.get(feature, np.nan)) <= 0.25)),
                "mechanistic_rationale": MECHANISTIC_EXPLANATIONS.get(feature, ""),
            }
        )
    screening_df = pd.DataFrame(screening_rows).sort_values(
        ["screen_recommended", "screen_delta_adj_r_squared", "screen_delta_aic"],
        ascending=[False, False, False],
    )
    selected = list(base)
    for _, row in screening_df.iterrows():
        feature = str(row["feature"])
        if not bool(row.get("screen_recommended", False)):
            continue
        candidate = [*selected, feature]
        cols = list(dict.fromkeys([target, *candidate]))
        work = df[cols].copy().replace([np.inf, -np.inf], np.nan).dropna()
        if len(work) <= len(candidate) + 1:
            continue
        selected = candidate
    return selected, screening_df


def _compare_feature_sets(
    df: pd.DataFrame,
    heater_id: str,
    model_name: str,
    target: str,
    legacy_features: Iterable[str],
    expanded_features: Iterable[str],
) -> tuple[object, object, pd.DataFrame, pd.DataFrame]:
    selected_expanded_features, screening_df = _screen_optional_features(df, target, legacy_features, expanded_features)
    all_features = list(dict.fromkeys([*list(legacy_features), *selected_expanded_features]))
    _, common_df = _fit_ols_on_complete_cases(df, all_features, target)
    # Refit both variants on the same complete-case rows for a fair R^2 comparison.
    legacy_model = _fit_ols(common_df, legacy_features, target)
    expanded_model = _fit_ols(common_df, selected_expanded_features, target)
    comparison = pd.DataFrame(
        [
            {
                "heater_id": heater_id,
                "model_name": model_name,
                "target": target,
                "legacy_n_obs": int(legacy_model.nobs),
                "expanded_n_obs": int(expanded_model.nobs),
                "legacy_r_squared": float(legacy_model.rsquared),
                "expanded_r_squared": float(expanded_model.rsquared),
                "delta_r_squared": float(expanded_model.rsquared - legacy_model.rsquared),
                "legacy_adj_r_squared": float(legacy_model.rsquared_adj),
                "expanded_adj_r_squared": float(expanded_model.rsquared_adj),
                "delta_adj_r_squared": float(expanded_model.rsquared_adj - legacy_model.rsquared_adj),
                "legacy_aic": float(legacy_model.aic),
                "expanded_aic": float(expanded_model.aic),
                "delta_aic": float(legacy_model.aic - expanded_model.aic),
                "expanded_candidate_features": ", ".join(expanded_features),
                "expanded_selected_features": ", ".join(selected_expanded_features),
            }
        ]
    )
    if not screening_df.empty:
        screening_text = "; ".join(
            f"{row.feature}:{row.screen_delta_adj_r_squared:.4f}"
            for row in screening_df.itertuples(index=False)
            if pd.notna(row.screen_delta_adj_r_squared)
        )
        comparison["optional_feature_screening"] = screening_text
    screening_df.insert(0, "target", target)
    screening_df.insert(0, "model_name", model_name)
    screening_df.insert(0, "heater_id", heater_id)
    return legacy_model, expanded_model, comparison, screening_df


def _compare_to_forced_feature_set(
    df: pd.DataFrame,
    heater_id: str,
    model_name: str,
    target: str,
    legacy_features: Iterable[str],
    forced_features: Iterable[str],
    *,
    note: str = "",
) -> tuple[object, object, pd.DataFrame, pd.DataFrame]:
    forced_feature_list = list(forced_features)
    all_features = list(dict.fromkeys([*list(legacy_features), *forced_feature_list]))
    _, common_df = _fit_ols_on_complete_cases(df, all_features, target)
    legacy_model = _fit_ols(common_df, legacy_features, target)
    forced_model = _fit_ols(common_df, forced_feature_list, target)
    comparison = pd.DataFrame(
        [
            {
                "heater_id": heater_id,
                "model_name": model_name,
                "target": target,
                "legacy_n_obs": int(legacy_model.nobs),
                "expanded_n_obs": int(forced_model.nobs),
                "legacy_r_squared": float(legacy_model.rsquared),
                "expanded_r_squared": float(forced_model.rsquared),
                "delta_r_squared": float(forced_model.rsquared - legacy_model.rsquared),
                "legacy_adj_r_squared": float(legacy_model.rsquared_adj),
                "expanded_adj_r_squared": float(forced_model.rsquared_adj),
                "delta_adj_r_squared": float(forced_model.rsquared_adj - legacy_model.rsquared_adj),
                "legacy_aic": float(legacy_model.aic),
                "expanded_aic": float(forced_model.aic),
                "delta_aic": float(legacy_model.aic - forced_model.aic),
                "expanded_candidate_features": ", ".join(forced_feature_list),
                "expanded_selected_features": ", ".join(forced_feature_list),
                "optional_feature_screening": note,
            }
        ]
    )
    screening_df = pd.DataFrame(
        [
            {
                "heater_id": heater_id,
                "model_name": model_name,
                "target": target,
                "feature": feature,
                "screen_delta_r_squared": np.nan,
                "screen_delta_adj_r_squared": np.nan,
                "screen_delta_aic": np.nan,
                "screen_p_value": np.nan,
                "screen_recommended": True,
                "mechanistic_rationale": MECHANISTIC_EXPLANATIONS.get(feature, ""),
            }
            for feature in forced_feature_list
        ]
    )
    return legacy_model, forced_model, comparison, screening_df


def _safe_vif_matrix(df: pd.DataFrame, features: Iterable[str]) -> dict[str, float]:
    x = df[list(features)].copy()
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    if x.empty or len(x) <= len(list(features)):
        return {feature: float("nan") for feature in features}
    x_const = sm.add_constant(x, has_constant="add")
    out: dict[str, float] = {}
    for i, feature in enumerate(x.columns, start=1):
        try:
            out[feature] = float(variance_inflation_factor(x_const.values, i))
        except Exception:
            out[feature] = float("nan")
    return out


def _variable_relevance_table(
    df: pd.DataFrame,
    heater_id: str,
    model_name: str,
    target: str,
    features: Iterable[str],
    model,
) -> pd.DataFrame:
    feature_list = list(features)
    cols = list(dict.fromkeys([target, *feature_list]))
    work = df[cols].copy().replace([np.inf, -np.inf], np.nan).dropna()
    y_std = float(pd.to_numeric(work[target], errors="coerce").std(ddof=0)) if not work.empty else float("nan")
    vif_by_feature = _safe_vif_matrix(work, feature_list)
    rows: list[dict[str, float | str | bool]] = []
    for feature in feature_list:
        coef = float(model.params.get(feature, np.nan))
        p_value = float(model.pvalues.get(feature, np.nan))
        t_value = float(model.tvalues.get(feature, np.nan))
        x_std = float(pd.to_numeric(work[feature], errors="coerce").std(ddof=0)) if feature in work else float("nan")
        standardized_coef = coef * x_std / y_std if pd.notna(x_std) and pd.notna(y_std) and y_std != 0 else float("nan")
        reduced_features = [col for col in feature_list if col != feature]
        try:
            reduced_model = _fit_ols(work, reduced_features, target)
            delta_r_squared = float(model.rsquared - reduced_model.rsquared)
            delta_adj_r_squared = float(model.rsquared_adj - reduced_model.rsquared_adj)
            delta_aic = float(reduced_model.aic - model.aic)
        except Exception:
            delta_r_squared = float("nan")
            delta_adj_r_squared = float("nan")
            delta_aic = float("nan")
        recommend = bool(
            (pd.notna(delta_adj_r_squared) and delta_adj_r_squared > 0)
            or (pd.notna(p_value) and p_value <= 0.25)
        )
        rows.append(
            {
                "heater_id": heater_id,
                "model_name": model_name,
                "target": target,
                "feature": feature,
                "coef": coef,
                "standardized_coef": standardized_coef,
                "abs_standardized_coef": abs(standardized_coef) if pd.notna(standardized_coef) else np.nan,
                "p_value": p_value,
                "t_value": t_value,
                "vif": float(vif_by_feature.get(feature, np.nan)),
                "delta_r_squared_without_feature": delta_r_squared,
                "delta_adj_r_squared_without_feature": delta_adj_r_squared,
                "delta_aic_without_feature": delta_aic,
                "recommend_per_heater": recommend,
                "mechanistic_rationale": MECHANISTIC_EXPLANATIONS.get(feature, ""),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["recommend_per_heater", "delta_adj_r_squared_without_feature", "abs_standardized_coef"],
        ascending=[False, False, False],
    )


def _predict_from_params(df: pd.DataFrame, features: Iterable[str], params: pd.Series) -> pd.Series:
    x = sm.add_constant(df[list(features)], has_constant="add")
    aligned = x.reindex(columns=params.index, fill_value=0.0)
    return aligned @ params


def _impute_prediction_features(df: pd.DataFrame, features: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for feature in features:
        if feature not in out.columns:
            out[feature] = np.nan
        out[feature] = pd.to_numeric(out[feature], errors="coerce")
        median_value = out[feature].median()
        if pd.notna(median_value):
            out[feature] = out[feature].fillna(median_value)
    return out


def _r_squared_from_predictions(actual: pd.Series, predicted: pd.Series) -> float:
    joined = pd.DataFrame({"actual": actual, "predicted": predicted}).dropna()
    if len(joined) < 2:
        return float("nan")
    ss_res = float(np.square(joined["actual"] - joined["predicted"]).sum())
    ss_tot = float(np.square(joined["actual"] - joined["actual"].mean()).sum())
    if ss_tot == 0:
        return float("nan")
    return 1.0 - (ss_res / ss_tot)


def _apply_plot_window(ax) -> None:
    ax.set_xlim(left=PLOT_START_DATE)


def _apply_models(
    regime_df: pd.DataFrame,
    slope_df: pd.DataFrame,
    *,
    start_params: pd.Series,
    slope_params: pd.Series,
    clip_positive_slope: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    regime_out = _impute_prediction_features(regime_df, START_FEATURES)
    regime_out["pred_start_htc"] = _predict_from_params(regime_out, START_FEATURES, start_params)

    slope_out = _impute_prediction_features(slope_df, SLOPE_FEATURES)
    slope_out["pred_linear_slope_per_day"] = _predict_from_params(slope_out, SLOPE_FEATURES, slope_params)
    if clip_positive_slope:
        slope_out["pred_decay_slope_per_day"] = slope_out["pred_linear_slope_per_day"].clip(upper=0.0)
    else:
        slope_out["pred_decay_slope_per_day"] = slope_out["pred_linear_slope_per_day"]
    return regime_out, slope_out


def _apply_avg_slope_model(
    regime_df: pd.DataFrame,
    *,
    slope_params: pd.Series,
    clip_positive_slope: bool = True,
) -> pd.DataFrame:
    out = _impute_prediction_features(regime_df, AVG_SLOPE_FEATURES)
    out["pred_avg_linear_slope_per_day"] = _predict_from_params(out, AVG_SLOPE_FEATURES, slope_params)
    if clip_positive_slope:
        out["pred_avg_decay_slope_per_day"] = out["pred_avg_linear_slope_per_day"].clip(upper=0.0)
    else:
        out["pred_avg_decay_slope_per_day"] = out["pred_avg_linear_slope_per_day"]
    return out


def _plot_combined_htc_decay(
    regime_df: pd.DataFrame,
    slope_df: pd.DataFrame,
    heater_ts: pd.DataFrame,
    heater_id: str,
    output_path: Path,
    title_suffix: str,
    start_r_squared: float,
    slope_r_squared: float,
    curve_label: str = "Predicted dynamic decay",
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    htc_col = f"HTC_{heater_id}"
    if htc_col not in heater_ts.columns:
        raise ValueError(f"Missing {htc_col} in train dataframe")

    work = regime_df.copy()
    work["start_time"] = pd.to_datetime(work["start_time"], errors="coerce")
    work["stop_time"] = pd.to_datetime(work["stop_time"], errors="coerce")
    work = work.loc[pd.to_datetime(work.get("stop_time"), errors="coerce") >= PLOT_START_DATE].copy()
    heater_plot = heater_ts.copy()
    heater_plot["Time"] = pd.to_datetime(heater_plot["Time"], errors="coerce")
    heater_plot = heater_plot.loc[heater_plot["Time"] >= PLOT_START_DATE].copy()

    plt.figure(figsize=(16, 8))
    plt.plot(
        heater_plot["Time"],
        heater_plot[htc_col],
        label=f"{htc_col} (cleaned)",
        color="tab:blue",
        alpha=0.7,
        linewidth=1.5,
    )
    if "actual_start_time" in work.columns and "actual_start_value" in work.columns:
        actual_time = pd.to_datetime(work["actual_start_time"], errors="coerce")
        actual_value = pd.to_numeric(work["actual_start_value"], errors="coerce")
    else:
        actual_time = work["start_time"]
        actual_value = pd.to_numeric(work["htc_start_value"], errors="coerce")
    plt.scatter(actual_time, actual_value, label="Actual start HTC", color="tab:red", s=60, zorder=5)
    plt.scatter(
        actual_time,
        work["pred_start_htc"],
        label="Predicted start HTC",
        color="tab:orange",
        marker="x",
        s=70,
        zorder=5,
    )

    for idx, row in work.iterrows():
        start = pd.to_datetime(row.get("actual_start_time"), errors="coerce")
        stop = row["stop_time"]
        pred_start = row["pred_start_htc"]
        regime_slopes = slope_df.loc[slope_df["regime_id"] == row["regime_id"]].copy()
        regime_slopes["Time"] = pd.to_datetime(regime_slopes["Time"], errors="coerce")
        regime_slopes["next_time"] = pd.to_datetime(regime_slopes["next_time"], errors="coerce")
        regime_slopes = regime_slopes.sort_values("Time")
        if pd.isna(start) or pd.isna(stop) or pd.isna(pred_start) or regime_slopes.empty:
            continue

        curve_times = [start]
        curve_htc = [float(pred_start)]
        current_htc = float(pred_start)
        for _, slope_row in regime_slopes.iterrows():
            dt_days = pd.to_numeric(slope_row.get("dt_days"), errors="coerce")
            pred_slope = pd.to_numeric(slope_row.get("pred_decay_slope_per_day"), errors="coerce")
            next_time = pd.to_datetime(slope_row.get("next_time"), errors="coerce")
            if pd.isna(dt_days) or pd.isna(pred_slope) or pd.isna(next_time):
                continue
            current_htc = current_htc + float(pred_slope) * float(dt_days)
            curve_times.append(next_time)
            curve_htc.append(current_htc)
        plt.plot(
            curve_times,
            curve_htc,
            color="tab:green",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            label=curve_label if idx == 0 else "",
        )

    plt.xlabel("Date")
    plt.ylabel("HTC")
    plt.title(
        f"Heater {heater_id}: actual HTC with predicted starts and decay curves ({title_suffix})\n"
        f"Start model R^2 = {start_r_squared:.3f}, Slope model R^2 = {slope_r_squared:.3f}"
    )
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    _apply_plot_window(plt.gca())
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _plot_combined_htc_decay_avg(
    regime_df: pd.DataFrame,
    heater_ts: pd.DataFrame,
    heater_id: str,
    output_path: Path,
    title_suffix: str,
    start_r_squared: float,
    slope_r_squared: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    htc_col = f"HTC_{heater_id}"
    if htc_col not in heater_ts.columns:
        raise ValueError(f"Missing {htc_col} in train dataframe")

    work = regime_df.copy()
    work["start_time"] = pd.to_datetime(work["start_time"], errors="coerce")
    work["stop_time"] = pd.to_datetime(work["stop_time"], errors="coerce")
    work = work.loc[pd.to_datetime(work.get("stop_time"), errors="coerce") >= PLOT_START_DATE].copy()
    heater_plot = heater_ts.copy()
    heater_plot["Time"] = pd.to_datetime(heater_plot["Time"], errors="coerce")
    heater_plot = heater_plot.loc[heater_plot["Time"] >= PLOT_START_DATE].copy()

    plt.figure(figsize=(16, 8))
    plt.plot(
        heater_plot["Time"],
        heater_plot[htc_col],
        label=f"{htc_col} (cleaned)",
        color="tab:blue",
        alpha=0.7,
        linewidth=1.5,
    )
    actual_time = pd.to_datetime(work["actual_start_time"], errors="coerce")
    actual_value = pd.to_numeric(work["actual_start_value"], errors="coerce")
    plt.scatter(actual_time, actual_value, label="Actual start HTC", color="tab:red", s=60, zorder=5)
    plt.scatter(actual_time, work["pred_start_htc"], label="Predicted start HTC", color="tab:orange", marker="x", s=70, zorder=5)

    for idx, row in work.iterrows():
        start = pd.to_datetime(row.get("actual_start_time"), errors="coerce")
        stop = pd.to_datetime(row.get("stop_time"), errors="coerce")
        pred_start = pd.to_numeric(row.get("pred_start_htc"), errors="coerce")
        pred_slope = pd.to_numeric(row.get("pred_avg_decay_slope_per_day"), errors="coerce")
        if pd.isna(start) or pd.isna(stop) or pd.isna(pred_start) or pd.isna(pred_slope):
            continue
        regime_times = pd.date_range(start=start, end=stop, freq="D")
        days_since_start = (regime_times - start).total_seconds() / 86400.0
        pred_htc = pred_start + pred_slope * days_since_start
        plt.plot(
            regime_times,
            pred_htc,
            color="tab:purple",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            label="Predicted averaged decay" if idx == 0 else "",
        )

    plt.xlabel("Date")
    plt.ylabel("HTC")
    plt.title(
        f"Heater {heater_id}: actual HTC with predicted starts and averaged decay curves ({title_suffix})\n"
        f"Start model R^2 = {start_r_squared:.3f}, Averaged slope model R^2 = {slope_r_squared:.3f}"
    )
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    _apply_plot_window(plt.gca())
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _plot_multi_heater_panel(
    regime_results: dict[str, pd.DataFrame],
    slope_results: dict[str, pd.DataFrame],
    heater_ts_by_id: dict[str, pd.DataFrame],
    output_path: Path,
    title_suffix: str,
    r_squared_by_heater: dict[str, tuple[float, float]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(regime_results), 1, figsize=(16, 5 * len(regime_results)), sharex=False)
    if len(regime_results) == 1:
        axes = [axes]

    for ax, heater_id in zip(axes, regime_results):
        work = regime_results[heater_id].copy()
        slope_work = slope_results[heater_id].copy()
        htc_col = f"HTC_{heater_id}"
        heater_ts = heater_ts_by_id[heater_id]
        work["stop_time"] = pd.to_datetime(work["stop_time"], errors="coerce")
        work = work.loc[work["stop_time"] >= PLOT_START_DATE].copy()
        heater_plot = heater_ts.copy()
        heater_plot["Time"] = pd.to_datetime(heater_plot["Time"], errors="coerce")
        heater_plot = heater_plot.loc[heater_plot["Time"] >= PLOT_START_DATE].copy()

        ax.plot(heater_plot["Time"], heater_plot[htc_col], color="tab:blue", alpha=0.7, linewidth=1.2)
        if "actual_start_time" in work.columns and "actual_start_value" in work.columns:
            actual_time = pd.to_datetime(work["actual_start_time"], errors="coerce")
            actual_value = pd.to_numeric(work["actual_start_value"], errors="coerce")
        else:
            actual_time = work["start_time"]
            actual_value = pd.to_numeric(work["htc_start_value"], errors="coerce")
        ax.scatter(actual_time, actual_value, color="tab:red", s=35, label="Actual start HTC")
        ax.scatter(actual_time, work["pred_start_htc"], color="tab:orange", marker="x", s=45, label="Predicted start HTC")

        for idx, row in work.iterrows():
            start = pd.to_datetime(row.get("actual_start_time"), errors="coerce")
            pred_start = row["pred_start_htc"]
            regime_slopes = slope_work.loc[slope_work["regime_id"] == row["regime_id"]].copy()
            regime_slopes["Time"] = pd.to_datetime(regime_slopes["Time"], errors="coerce")
            regime_slopes["next_time"] = pd.to_datetime(regime_slopes["next_time"], errors="coerce")
            regime_slopes = regime_slopes.sort_values("Time")
            if pd.isna(start) or pd.isna(pred_start) or regime_slopes.empty:
                continue
            curve_times = [start]
            curve_htc = [float(pred_start)]
            current_htc = float(pred_start)
            for _, slope_row in regime_slopes.iterrows():
                dt_days = pd.to_numeric(slope_row.get("dt_days"), errors="coerce")
                pred_slope = pd.to_numeric(slope_row.get("pred_decay_slope_per_day"), errors="coerce")
                next_time = pd.to_datetime(slope_row.get("next_time"), errors="coerce")
                if pd.isna(dt_days) or pd.isna(pred_slope) or pd.isna(next_time):
                    continue
                current_htc = current_htc + float(pred_slope) * float(dt_days)
                curve_times.append(next_time)
                curve_htc.append(current_htc)
            ax.plot(
                curve_times,
                curve_htc,
                color="tab:green",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                label="Predicted dynamic decay" if idx == 0 else "",
            )

        start_r_squared, slope_r_squared = r_squared_by_heater[heater_id]
        ax.set_title(
            f"Heater {heater_id} ({title_suffix})\n"
            f"Start R^2 = {start_r_squared:.3f}, Slope R^2 = {slope_r_squared:.3f}"
        )
        ax.set_ylabel("HTC")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        _apply_plot_window(ax)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_multi_heater_panel_avg(
    regime_results: dict[str, pd.DataFrame],
    heater_ts_by_id: dict[str, pd.DataFrame],
    output_path: Path,
    title_suffix: str,
    r_squared_by_heater: dict[str, tuple[float, float]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(regime_results), 1, figsize=(16, 5 * len(regime_results)), sharex=False)
    if len(regime_results) == 1:
        axes = [axes]

    for ax, heater_id in zip(axes, regime_results):
        work = regime_results[heater_id].copy()
        heater_ts = heater_ts_by_id[heater_id]
        htc_col = f"HTC_{heater_id}"
        work["stop_time"] = pd.to_datetime(work["stop_time"], errors="coerce")
        work = work.loc[work["stop_time"] >= PLOT_START_DATE].copy()
        heater_plot = heater_ts.copy()
        heater_plot["Time"] = pd.to_datetime(heater_plot["Time"], errors="coerce")
        heater_plot = heater_plot.loc[heater_plot["Time"] >= PLOT_START_DATE].copy()

        ax.plot(heater_plot["Time"], heater_plot[htc_col], color="tab:blue", alpha=0.7, linewidth=1.2)
        actual_time = pd.to_datetime(work["actual_start_time"], errors="coerce")
        actual_value = pd.to_numeric(work["actual_start_value"], errors="coerce")
        ax.scatter(actual_time, actual_value, color="tab:red", s=35, label="Actual start HTC")
        ax.scatter(actual_time, work["pred_start_htc"], color="tab:orange", marker="x", s=45, label="Predicted start HTC")

        for idx, row in work.iterrows():
            start = pd.to_datetime(row.get("actual_start_time"), errors="coerce")
            stop = pd.to_datetime(row.get("stop_time"), errors="coerce")
            pred_start = pd.to_numeric(row.get("pred_start_htc"), errors="coerce")
            pred_slope = pd.to_numeric(row.get("pred_avg_decay_slope_per_day"), errors="coerce")
            if pd.isna(start) or pd.isna(stop) or pd.isna(pred_start) or pd.isna(pred_slope):
                continue
            regime_times = pd.date_range(start=start, end=stop, freq="D")
            days_since_start = (regime_times - start).total_seconds() / 86400.0
            pred_htc = pred_start + pred_slope * days_since_start
            ax.plot(
                regime_times,
                pred_htc,
                color="tab:purple",
                linestyle="--",
                linewidth=1.2,
                alpha=0.8,
                label="Predicted averaged decay" if idx == 0 else "",
            )

        start_r_squared, slope_r_squared = r_squared_by_heater[heater_id]
        ax.set_title(
            f"Heater {heater_id} ({title_suffix})\n"
            f"Start R^2 = {start_r_squared:.3f}, Averaged slope R^2 = {slope_r_squared:.3f}"
        )
        ax.set_ylabel("HTC")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        _apply_plot_window(ax)

    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _parameter_row(heater_id: str, model_name: str, model) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "heater_id": heater_id,
        "model_name": model_name,
        "n_obs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
    }
    for name, value in model.params.items():
        row[name] = float(value)
    return row


def _aggregate_variable_relevance(relevance_tables: list[pd.DataFrame]) -> pd.DataFrame:
    if not relevance_tables:
        return pd.DataFrame()
    all_rows = pd.concat(relevance_tables, ignore_index=True)
    grouped = (
        all_rows.groupby(["model_name", "target", "feature"], as_index=False)
        .agg(
            heater_count=("heater_id", "nunique"),
            recommended_heater_count=("recommend_per_heater", "sum"),
            median_p_value=("p_value", "median"),
            mean_abs_standardized_coef=("abs_standardized_coef", "mean"),
            mean_delta_adj_r_squared_without_feature=("delta_adj_r_squared_without_feature", "mean"),
            positive_delta_adj_r_squared_count=("delta_adj_r_squared_without_feature", lambda s: int(pd.Series(s).gt(0).sum())),
            mechanistic_rationale=("mechanistic_rationale", "first"),
        )
    )
    grouped["recommend_overall"] = (
        grouped["recommended_heater_count"] >= np.ceil(grouped["heater_count"] / 2.0)
    ) | (
        grouped["positive_delta_adj_r_squared_count"] >= np.ceil(grouped["heater_count"] / 2.0)
    )
    return grouped.sort_values(
        ["model_name", "recommend_overall", "mean_delta_adj_r_squared_without_feature", "mean_abs_standardized_coef"],
        ascending=[True, False, False, False],
    )


def _write_summary(
    heater_id: str,
    start_legacy_model,
    start_model,
    avg_legacy_model,
    avg_slope_model,
    dynamic_legacy_model,
    dynamic_slope_model,
    comparison_df: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.write_text(
        (
            "Feature-set comparison (legacy vs expanded)\n"
            f"{comparison_df.to_string(index=False)}\n\n"
            "Model 1: refined actual HTC start value ~ expanded MaxHTC feature set\n"
            f"Legacy features: {', '.join(LEGACY_START_FEATURES)}\n"
            f"Expanded features: {', '.join(START_FEATURES)}\n\n"
            "Legacy model summary\n"
            f"{start_legacy_model.summary().as_text()}\n\n"
            "Expanded model summary\n"
            f"{start_model.summary().as_text()}\n\n"
            "Model 2A: regime-averaged HTC slope target ~ expanded decay feature set\n"
            f"Legacy features: {', '.join(LEGACY_AVG_SLOPE_FEATURES)}\n"
            f"Expanded features: {', '.join(AVG_SLOPE_FEATURES)}\n\n"
            "Legacy model summary\n"
            f"{avg_legacy_model.summary().as_text()}\n\n"
            "Expanded model summary\n"
            f"{avg_slope_model.summary().as_text()}\n\n"
            "Model 2B: daily HTC slope target ~ expanded dynamic decay feature set\n"
            f"Legacy features: {', '.join(LEGACY_SLOPE_FEATURES)}\n"
            f"Expanded features: {', '.join(SLOPE_FEATURES)}\n\n"
            "Legacy model summary\n"
            f"{dynamic_legacy_model.summary().as_text()}\n\n"
            "Expanded model summary\n"
            f"{dynamic_slope_model.summary().as_text()}\n"
        ),
        encoding="utf-8",
    )


def _write_readable_tables_for_heater(
    heater_id: str,
    output_dir: Path,
    comparison_table: pd.DataFrame,
    screening_table: pd.DataFrame,
    relevance_table: pd.DataFrame,
) -> None:
    heater_comparison = comparison_table.loc[comparison_table["heater_id"] == heater_id].copy()
    heater_screening = screening_table.loc[screening_table["heater_id"] == heater_id].copy()
    heater_relevance = relevance_table.loc[relevance_table["heater_id"] == heater_id].copy()

    md_path = output_dir / f"{heater_id}_readable_model_tables.md"
    sections: list[str] = [f"# Heater {heater_id} Model Tables", ""]

    if not heater_comparison.empty:
        sections.extend(
            [
                "## Feature Set Comparison",
                "",
                heater_comparison.to_string(index=False),
                "",
            ]
        )
    if not heater_screening.empty:
        for model_name, model_df in heater_screening.groupby("model_name", sort=False):
            sections.extend(
                [
                    f"## Optional Feature Screening - {model_name}",
                    "",
                    model_df.to_string(index=False),
                    "",
                ]
            )
    if not heater_relevance.empty:
        for model_name, model_df in heater_relevance.groupby("model_name", sort=False):
            sections.extend(
                [
                    f"## Variable Relevance - {model_name}",
                    "",
                    model_df.to_string(index=False),
                    "",
                ]
            )

    md_path.write_text("\n".join(sections), encoding="utf-8")


def _save_heater_parameter_bundle(
    heater_id: str,
    output_dir: Path,
    comparison_table: pd.DataFrame,
    fitted_models: dict[str, tuple[object, object, object]],
) -> None:
    if heater_id not in fitted_models:
        return
    start_model, avg_model, dynamic_model = fitted_models[heater_id]
    comparison_rows = comparison_table.loc[comparison_table["heater_id"] == heater_id].copy()

    alias_prefix_by_model = {
        "start_model": "A",
        "avg_slope_model": "B",
        "dynamic_slope_model": "C",
    }

    def _parameter_alias_rows(model_name: str, fitted_model) -> list[dict[str, object]]:
        prefix = alias_prefix_by_model[model_name]
        alias_rows: list[dict[str, object]] = []
        for idx, (param_name, coefficient) in enumerate(fitted_model.params.items()):
            alias_rows.append(
                {
                    "alias": f"{prefix}{idx}",
                    "parameter_name": param_name,
                    "coefficient": float(coefficient),
                }
            )
        return alias_rows

    def _model_payload(model_name: str, feature_candidates: list[str], fitted_model) -> dict[str, object]:
        selected_features = [name for name in fitted_model.params.index if name != "const"]
        comparison_row = comparison_rows.loc[comparison_rows["model_name"] == model_name]
        alias_rows = _parameter_alias_rows(model_name, fitted_model)
        clip_positive_prediction = model_name in {"avg_slope_model", "dynamic_slope_model"}
        return {
            "heater_id": heater_id,
            "model_name": model_name,
            "selected_features": ", ".join(selected_features),
            "candidate_features": ", ".join(feature_candidates),
            "intercept": float(fitted_model.params.get("const", 0.0)),
            "r_squared": float(fitted_model.rsquared),
            "adj_r_squared": float(fitted_model.rsquared_adj),
            "n_obs": int(fitted_model.nobs),
            "parameters_json": json.dumps({k: float(v) for k, v in fitted_model.params.items()}),
            "parameter_aliases_json": json.dumps(alias_rows),
            "comparison_delta_r_squared": float(comparison_row["delta_r_squared"].iloc[0]) if not comparison_row.empty else np.nan,
            "comparison_delta_adj_r_squared": float(comparison_row["delta_adj_r_squared"].iloc[0]) if not comparison_row.empty else np.nan,
            "clip_positive_prediction": clip_positive_prediction,
            "prediction_postprocess": "clip_upper_0" if clip_positive_prediction else "",
        }

    bundle_df = pd.DataFrame(
        [
            _model_payload("start_model", START_FEATURES, start_model),
            _model_payload("avg_slope_model", AVG_SLOPE_FEATURES, avg_model),
            _model_payload("dynamic_slope_model", SLOPE_FEATURES, dynamic_model),
        ]
    )
    bundle_df.to_csv(output_dir / f"{heater_id}_optimization_parameter_bundle.csv", index=False)

    long_rows: list[dict[str, object]] = []
    for model_name, fitted_model in [
        ("start_model", start_model),
        ("avg_slope_model", avg_model),
        ("dynamic_slope_model", dynamic_model),
    ]:
        for row in _parameter_alias_rows(model_name, fitted_model):
            long_rows.append(
                {
                    "heater_id": heater_id,
                    "model_name": model_name,
                    "alias": row["alias"],
                    "parameter_name": row["parameter_name"],
                    "coefficient": row["coefficient"],
                }
            )
    pd.DataFrame(long_rows).to_csv(
        output_dir / f"{heater_id}_optimization_parameter_alias_table.csv",
        index=False,
    )

    json_payload = {
        "heater_id": heater_id,
        "models": {
            "start_model": {
                "parameters": _parameter_alias_rows("start_model", start_model),
                "parameter_map": {k: float(v) for k, v in start_model.params.items()},
                "clip_positive_prediction": False,
                "prediction_postprocess": "",
            },
            "avg_slope_model": {
                "parameters": _parameter_alias_rows("avg_slope_model", avg_model),
                "parameter_map": {k: float(v) for k, v in avg_model.params.items()},
                "clip_positive_prediction": True,
                "prediction_postprocess": "clip_upper_0",
            },
            "dynamic_slope_model": {
                "parameters": _parameter_alias_rows("dynamic_slope_model", dynamic_model),
                "parameter_map": {k: float(v) for k, v in dynamic_model.params.items()},
                "clip_positive_prediction": True,
                "prediction_postprocess": "clip_upper_0",
            },
        },
    }
    (output_dir / f"{heater_id}_optimization_parameter_bundle.json").write_text(
        json.dumps(json_payload, indent=2),
        encoding="utf-8",
    )


def main():
    output_dir = PROJECT_ROOT / "dataanalysis" / "empirical_model_development"
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("START: loading shared datasets")
    regimes, u2_df, si_maxht, acid_df = _load_shared_inputs()
    acid_df = _prepare_acid_history(acid_df)
    heater_a_df = get_train_df("A")
    if heater_a_df.empty:
        raise ValueError("Could not load cleaned train A dataframe from cleaned_data.json")
    process_cols = ["Time"]
    if "plant_avg_liquor_caustic_ratio" in heater_a_df.columns:
        process_cols.append("plant_avg_liquor_caustic_ratio")
    else:
        heater_a_df["plant_avg_liquor_caustic_ratio"] = np.nan
        process_cols.append("plant_avg_liquor_caustic_ratio")
    process_context = heater_a_df[process_cols].copy().drop_duplicates(subset=["Time"])

    fitted_results: dict[str, pd.DataFrame] = {}
    fitted_avg_results: dict[str, pd.DataFrame] = {}
    fitted_slope_results: dict[str, pd.DataFrame] = {}
    transfer_results: dict[str, pd.DataFrame] = {}
    transfer_avg_results: dict[str, pd.DataFrame] = {}
    transfer_slope_results: dict[str, pd.DataFrame] = {}
    heater_ts_by_id: dict[str, pd.DataFrame] = {}
    fitted_models: dict[str, tuple[object, object, object]] = {}
    fitted_r_squared_by_heater: dict[str, tuple[float, float]] = {}
    fitted_avg_r_squared_by_heater: dict[str, tuple[float, float]] = {}
    transfer_r_squared_by_heater: dict[str, tuple[float, float]] = {}
    transfer_avg_r_squared_by_heater: dict[str, tuple[float, float]] = {}
    parameter_rows: list[dict[str, float | str]] = []
    comparison_rows: list[pd.DataFrame] = []
    screening_rows: list[pd.DataFrame] = []
    relevance_tables: list[pd.DataFrame] = []

    for heater_id in HEATER_IDS:
        print(f"START: preparing heater {heater_id}")
        heater_ts = heater_a_df[["Time", f"HTC_{heater_id}", f"OUTLET_TEMP_{heater_id}"]].copy()
        regime_df, slope_df = _prepare_heater_dataset(
            heater_id,
            regimes,
            u2_df,
            si_maxht,
            acid_df,
            heater_ts,
            process_context,
        )
        start_legacy_model, start_model, start_comparison, start_screening = _compare_feature_sets(
            regime_df,
            heater_id,
            "start_model",
            "actual_start_value",
            LEGACY_START_FEATURES,
            START_FEATURES,
        )
        avg_legacy_model, avg_slope_model, avg_comparison, avg_screening = _compare_feature_sets(
            regime_df,
            heater_id,
            "avg_slope_model",
            "avg_linear_slope_target",
            LEGACY_AVG_SLOPE_FEATURES,
            AVG_SLOPE_FEATURES,
        )
        avg_selected_features = [name for name in avg_slope_model.params.index if name != "const"]
        dynamic_legacy_model, slope_model, dynamic_comparison, dynamic_screening = _compare_to_forced_feature_set(
            slope_df,
            heater_id,
            "dynamic_slope_model",
            "linear_slope_target",
            LEGACY_SLOPE_FEATURES,
            avg_selected_features,
            note="Dynamic slope model forced to use the same selected variables as avg_slope_model.",
        )
        comparison_rows.extend([start_comparison, avg_comparison, dynamic_comparison])
        screening_rows.extend([start_screening, avg_screening, dynamic_screening])
        start_selected_features = [name for name in start_model.params.index if name != "const"]
        dynamic_selected_features = [name for name in slope_model.params.index if name != "const"]
        start_relevance = _variable_relevance_table(regime_df, heater_id, "start_model", "actual_start_value", start_selected_features, start_model)
        avg_relevance = _variable_relevance_table(regime_df, heater_id, "avg_slope_model", "avg_linear_slope_target", avg_selected_features, avg_slope_model)
        dynamic_relevance = _variable_relevance_table(slope_df, heater_id, "dynamic_slope_model", "linear_slope_target", dynamic_selected_features, slope_model)
        relevance_tables.extend([start_relevance, avg_relevance, dynamic_relevance])

        fitted_regime_df, fitted_slope_df = _apply_models(
            regime_df,
            slope_df,
            start_params=start_model.params,
            slope_params=slope_model.params,
            clip_positive_slope=True,
        )
        fitted_avg_regime_df = _apply_avg_slope_model(
            fitted_regime_df,
            slope_params=avg_slope_model.params,
            clip_positive_slope=True,
        )
        fitted_results[heater_id] = fitted_regime_df
        fitted_avg_results[heater_id] = fitted_avg_regime_df
        fitted_slope_results[heater_id] = fitted_slope_df
        fitted_models[heater_id] = (start_model, avg_slope_model, slope_model)
        fitted_r_squared_by_heater[heater_id] = (float(start_model.rsquared), float(slope_model.rsquared))
        fitted_avg_r_squared_by_heater[heater_id] = (float(start_model.rsquared), float(avg_slope_model.rsquared))
        heater_ts_by_id[heater_id] = heater_ts

        parameter_rows.append(_parameter_row(heater_id, "start_model", start_model))
        parameter_rows.append(_parameter_row(heater_id, "avg_slope_model", avg_slope_model))
        parameter_rows.append(_parameter_row(heater_id, "dynamic_slope_model", slope_model))

        fitted_csv = output_dir / f"{heater_id}_empirical_model_dataset.csv"
        avg_csv = output_dir / f"{heater_id}_averaged_slope_dataset.csv"
        slope_csv = output_dir / f"{heater_id}_dynamic_slope_dataset.csv"
        summary_path = output_dir / f"{heater_id}_empirical_model_summary.txt"
        start_relevance_path = output_dir / f"{heater_id}_start_model_variable_relevance.csv"
        avg_relevance_path = output_dir / f"{heater_id}_avg_slope_model_variable_relevance.csv"
        dynamic_relevance_path = output_dir / f"{heater_id}_dynamic_slope_model_variable_relevance.csv"
        fitted_avg_regime_df.to_csv(fitted_csv, index=False)
        fitted_avg_regime_df.to_csv(avg_csv, index=False)
        fitted_slope_df.to_csv(slope_csv, index=False)
        start_relevance.to_csv(start_relevance_path, index=False)
        avg_relevance.to_csv(avg_relevance_path, index=False)
        dynamic_relevance.to_csv(dynamic_relevance_path, index=False)
        _write_summary(
            heater_id,
            start_legacy_model,
            start_model,
            avg_legacy_model,
            avg_slope_model,
            dynamic_legacy_model,
            slope_model,
            pd.concat([start_comparison, avg_comparison, dynamic_comparison], ignore_index=True),
            summary_path,
        )

        fitted_plot_avg = plot_dir / f"{heater_id}_predicted_decay_per_regime_avg.png"
        _plot_combined_htc_decay_avg(
            fitted_avg_regime_df,
            heater_ts_by_id[heater_id],
            heater_id,
            fitted_plot_avg,
            title_suffix="heater-specific averaged fit",
            start_r_squared=float(start_model.rsquared),
            slope_r_squared=float(avg_slope_model.rsquared),
        )

        fitted_plot = plot_dir / f"{heater_id}_predicted_decay_per_regime_dynamic.png"
        _plot_combined_htc_decay(
            fitted_regime_df,
            fitted_slope_df,
            heater_ts_by_id[heater_id],
            heater_id,
            fitted_plot,
            title_suffix="heater-specific fit",
            start_r_squared=float(start_model.rsquared),
            slope_r_squared=float(slope_model.rsquared),
        )

        if heater_id == "16A":
            for smoothing_window_days in (3, 5, 10, 15):
                smoothed_slope_df = _build_time_varying_slope_dataset(
                    regime_df,
                    heater_ts,
                    heater_id,
                    u2_df,
                    si_maxht,
                    acid_df,
                    process_context,
                    smoothing_window_days=smoothing_window_days,
                )
                _, smoothed_slope_model, _, _ = _compare_to_forced_feature_set(
                    smoothed_slope_df,
                    heater_id,
                    f"dynamic_slope_model_{smoothing_window_days}day_avg",
                    "linear_slope_target",
                    LEGACY_SLOPE_FEATURES,
                    avg_selected_features,
                    note=(
                        f"Dynamic slope model with trailing {smoothing_window_days}-day HTC averaging "
                        "forced to use the same selected variables as avg_slope_model."
                    ),
                )
                fitted_regime_smoothed_df, fitted_smoothed_slope_df = _apply_models(
                    regime_df,
                    smoothed_slope_df,
                    start_params=start_model.params,
                    slope_params=smoothed_slope_model.params,
                    clip_positive_slope=True,
                )
                fitted_smoothed_slope_df.to_csv(
                    output_dir / f"{heater_id}_dynamic_slope_{smoothing_window_days}day_average_dataset.csv",
                    index=False,
                )
                _plot_combined_htc_decay(
                    fitted_regime_smoothed_df,
                    fitted_smoothed_slope_df,
                    heater_ts_by_id[heater_id],
                    heater_id,
                    plot_dir / f"{heater_id}_predicted_decay_per_regime_dynamic_{smoothing_window_days}day_average.png",
                    title_suffix=f"heater-specific {smoothing_window_days}-day averaged dynamic fit",
                    start_r_squared=float(start_model.rsquared),
                    slope_r_squared=float(smoothed_slope_model.rsquared),
                    curve_label=f"Predicted {smoothing_window_days}-day averaged dynamic decay",
                )

    params_table = pd.DataFrame(parameter_rows)
    params_table.to_csv(output_dir / "heater_linear_model_parameters.csv", index=False)
    comparison_table = pd.concat(comparison_rows, ignore_index=True)
    comparison_table.to_csv(output_dir / "heater_feature_set_comparison.csv", index=False)
    screening_table = pd.concat(screening_rows, ignore_index=True)
    screening_table.to_csv(output_dir / "heater_optional_feature_screening.csv", index=False)
    overall_relevance = pd.concat(relevance_tables, ignore_index=True)
    overall_relevance.to_csv(output_dir / "heater_variable_relevance_all.csv", index=False)
    _aggregate_variable_relevance(relevance_tables).to_csv(output_dir / "heater_variable_recommendations.csv", index=False)
    _write_readable_tables_for_heater("16A", output_dir, comparison_table, screening_table, overall_relevance)
    _save_heater_parameter_bundle("16A", output_dir, comparison_table, fitted_models)

    _plot_multi_heater_panel_avg(
        fitted_avg_results,
        heater_ts_by_id,
        plot_dir / "train_A_heater_specific_fitted_decay_panels_avg.png",
        title_suffix="heater-specific averaged fit",
        r_squared_by_heater=fitted_avg_r_squared_by_heater,
    )

    _plot_multi_heater_panel(
        fitted_results,
        fitted_slope_results,
        heater_ts_by_id,
        plot_dir / "train_A_heater_specific_fitted_decay_panels_dynamic.png",
        title_suffix="heater-specific dynamic fit",
        r_squared_by_heater=fitted_r_squared_by_heater,
    )

    base_start_model, base_avg_slope_model, base_slope_model = fitted_models["16A"]
    transfer_rows: list[dict[str, float | str]] = []
    for heater_id in ["17A", "18A", "19A"]:
        transferred_avg_regime_df = _apply_avg_slope_model(
            fitted_results[heater_id],
            slope_params=base_avg_slope_model.params,
            clip_positive_slope=True,
        )
        transferred_regime_df, transferred_slope_df = _apply_models(
            fitted_results[heater_id],
            fitted_slope_results[heater_id],
            start_params=base_start_model.params,
            slope_params=base_slope_model.params,
            clip_positive_slope=True,
        )
        transfer_avg_results[heater_id] = transferred_avg_regime_df
        transfer_results[heater_id] = transferred_regime_df
        transfer_slope_results[heater_id] = transferred_slope_df
        transfer_avg_start_r2 = _r_squared_from_predictions(
            transferred_avg_regime_df["actual_start_value"],
            transferred_avg_regime_df["pred_start_htc"],
        )
        transfer_avg_slope_r2 = _r_squared_from_predictions(
            transferred_avg_regime_df["avg_linear_slope_target"],
            transferred_avg_regime_df["pred_avg_linear_slope_per_day"],
        )
        transfer_avg_r_squared_by_heater[heater_id] = (transfer_avg_start_r2, transfer_avg_slope_r2)
        transfer_start_r2 = _r_squared_from_predictions(
            transferred_regime_df["actual_start_value"],
            transferred_regime_df["pred_start_htc"],
        )
        transfer_slope_r2 = _r_squared_from_predictions(
            transferred_slope_df["linear_slope_target"],
            transferred_slope_df["pred_linear_slope_per_day"],
        )
        transfer_r_squared_by_heater[heater_id] = (transfer_start_r2, transfer_slope_r2)

        transfer_plot_avg = plot_dir / f"{heater_id}_transfer_from_16A_decay_per_regime_avg.png"
        _plot_combined_htc_decay_avg(
            transferred_avg_regime_df,
            heater_ts_by_id[heater_id],
            heater_id,
            transfer_plot_avg,
            title_suffix="16A averaged parameter transfer",
            start_r_squared=transfer_avg_start_r2,
            slope_r_squared=transfer_avg_slope_r2,
        )

        transfer_plot = plot_dir / f"{heater_id}_transfer_from_16A_decay_per_regime_dynamic.png"
        _plot_combined_htc_decay(
            transferred_regime_df,
            transferred_slope_df,
            heater_ts_by_id[heater_id],
            heater_id,
            transfer_plot,
            title_suffix="16A parameter transfer",
            start_r_squared=transfer_start_r2,
            slope_r_squared=transfer_slope_r2,
        )

        transfer_summary = {
            "target_heater_id": heater_id,
            "source_heater_id": "16A",
            "avg_start_mae": float(
                (transferred_avg_regime_df["actual_start_value"] - transferred_avg_regime_df["pred_start_htc"]).abs().mean()
            ),
            "avg_slope_mae": float(
                (
                    transferred_avg_regime_df["avg_linear_slope_target"]
                    - transferred_avg_regime_df["pred_avg_linear_slope_per_day"]
                ).abs().mean()
            ),
            "start_mae": float(
                (transferred_regime_df["actual_start_value"] - transferred_regime_df["pred_start_htc"]).abs().mean()
            ),
            "slope_mae": float(
                (transferred_slope_df["linear_slope_target"] - transferred_slope_df["pred_linear_slope_per_day"]).abs().mean()
            ),
            "decay_slope_mae": float(
                (
                    transferred_slope_df["observed_decay_slope_per_day"]
                    - transferred_slope_df["pred_decay_slope_per_day"]
                ).abs().mean()
            ),
            "n_obs": int(len(transferred_slope_df)),
        }
        transfer_rows.append(transfer_summary)
        transferred_avg_regime_df.to_csv(output_dir / f"{heater_id}_transfer_from_16A_averaged_slope_dataset.csv", index=False)
        transferred_regime_df.to_csv(output_dir / f"{heater_id}_transfer_from_16A_dataset.csv", index=False)
        transferred_slope_df.to_csv(output_dir / f"{heater_id}_transfer_from_16A_dynamic_slope_dataset.csv", index=False)

    pd.DataFrame(transfer_rows).to_csv(output_dir / "heater_transferability_from_16A.csv", index=False)

    _plot_multi_heater_panel_avg(
        transfer_avg_results,
        heater_ts_by_id,
        plot_dir / "train_A_transferability_from_16A_decay_panels_avg.png",
        title_suffix="16A averaged parameter transfer",
        r_squared_by_heater=transfer_avg_r_squared_by_heater,
    )

    _plot_multi_heater_panel(
        transfer_results,
        transfer_slope_results,
        heater_ts_by_id,
        plot_dir / "train_A_transferability_from_16A_decay_panels_dynamic.png",
        title_suffix="16A dynamic parameter transfer",
        r_squared_by_heater=transfer_r_squared_by_heater,
    )

    print("Empirical multi-heater modeling complete.")
    print(f" - parameter table: {output_dir / 'heater_linear_model_parameters.csv'}")
    print(f" - feature comparison table: {output_dir / 'heater_feature_set_comparison.csv'}")
    print(f" - optional feature screening table: {output_dir / 'heater_optional_feature_screening.csv'}")
    print(f" - variable recommendation table: {output_dir / 'heater_variable_recommendations.csv'}")
    print(f" - transferability table: {output_dir / 'heater_transferability_from_16A.csv'}")
    print(f" - plots: {plot_dir}")


if __name__ == "__main__":
    main()
