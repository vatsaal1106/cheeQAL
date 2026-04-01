"""Operating-regime boundaries and per-regime decay metrics for cleaned heater data."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import clean_data as cdata
from .data_access import load_cleaned_json
from .paths import DATA_PROCESSED_DIR, PROJECT_ROOT


@dataclass(frozen=True)
class OutputPaths:
    json_path: Path
    csv_path: Path


def _safe_mpl_setup() -> None:
    cache_dir = DATA_PROCESSED_DIR / ".plot_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))


def _fit_mask(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.notna() & numeric.ne(0)


def _to_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if "Time" in df.columns:
        df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
        df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)
    return df


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(out) else out


def _pythonize(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _pythonize(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_pythonize(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _time_days(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=float)
    base = pd.to_datetime(series).reset_index(drop=True)
    return (base - base.iloc[0]).dt.total_seconds() / 86400.0


def _linear_fit_details(days: pd.Series, values: pd.Series) -> dict[str, Any]:
    if len(values) < 3 or days.nunique() < 2:
        return {
            "slope": None,
            "intercept": None,
            "r_squared": None,
            "residual_std_error": None,
            "slope_std_error": None,
            "intercept_std_error": None,
            "slope_ci95_low": None,
            "slope_ci95_high": None,
            "intercept_ci95_low": None,
            "intercept_ci95_high": None,
        }

    x = days.to_numpy(dtype=float)
    y = values.to_numpy(dtype=float)
    x_mean = float(x.mean())
    sxx = float(np.square(x - x_mean).sum())
    if sxx == 0:
        return {
            "slope": None,
            "intercept": None,
            "r_squared": None,
            "residual_std_error": None,
            "slope_std_error": None,
            "intercept_std_error": None,
            "slope_ci95_low": None,
            "slope_ci95_high": None,
            "intercept_ci95_low": None,
            "intercept_ci95_high": None,
        }

    slope, intercept = np.polyfit(x, y, deg=1)
    pred = slope * x + intercept
    resid = y - pred
    ss_res = float(np.square(resid).sum())
    ss_tot = float(np.square(y - y.mean()).sum())
    r_squared = None if ss_tot == 0 else 1.0 - (ss_res / ss_tot)

    dof = max(1, len(x) - 2)
    sigma2 = ss_res / dof
    sigma = float(np.sqrt(sigma2))
    slope_se = float(np.sqrt(sigma2 / sxx))
    intercept_se = float(np.sqrt(sigma2 * (1.0 / len(x) + (x_mean**2) / sxx)))
    z = 1.96

    return {
        "slope": _safe_float(slope),
        "intercept": _safe_float(intercept),
        "r_squared": _safe_float(r_squared),
        "residual_std_error": _safe_float(sigma),
        "slope_std_error": _safe_float(slope_se),
        "intercept_std_error": _safe_float(intercept_se),
        "slope_ci95_low": _safe_float(slope - z * slope_se),
        "slope_ci95_high": _safe_float(slope + z * slope_se),
        "intercept_ci95_low": _safe_float(intercept - z * intercept_se),
        "intercept_ci95_high": _safe_float(intercept + z * intercept_se),
    }


def _linear_fit_series(time_s: pd.Series, value_s: pd.Series) -> dict[str, pd.Series]:
    values = pd.to_numeric(value_s, errors="coerce")
    fit_mask = _fit_mask(values)
    fit = pd.Series(index=value_s.index, dtype=float)
    lower = pd.Series(index=value_s.index, dtype=float)
    upper = pd.Series(index=value_s.index, dtype=float)

    if int(fit_mask.sum()) < 3:
        return {"fit": fit, "lower": lower, "upper": upper}

    time_valid = pd.to_datetime(time_s[fit_mask]).reset_index(drop=True)
    values_valid = values[fit_mask].reset_index(drop=True).astype(float)
    days = _time_days(time_valid)
    details = _linear_fit_details(days, values_valid)
    if details["slope"] is None or details["intercept"] is None:
        return {"fit": fit, "lower": lower, "upper": upper}

    x = days.to_numpy(dtype=float)
    slope = float(details["slope"])
    intercept = float(details["intercept"])
    pred = slope * x + intercept
    fit.loc[fit_mask] = pred

    residual_std = details["residual_std_error"]
    if residual_std is not None:
        x_mean = float(x.mean())
        sxx = float(np.square(x - x_mean).sum())
        if sxx > 0:
            se_mean = np.sqrt((float(residual_std) ** 2) * (1.0 / len(x) + np.square(x - x_mean) / sxx))
            lower.loc[fit_mask] = pred - 1.96 * se_mean
            upper.loc[fit_mask] = pred + 1.96 * se_mean

    return {"fit": fit, "lower": lower, "upper": upper}


def _exp_fit_details(days: pd.Series, values: pd.Series) -> dict[str, Any]:
    positive_mask = values > 0
    if int(positive_mask.sum()) < 3 or days[positive_mask].nunique() < 2:
        return {
            "decay_constant": None,
            "initial_value": None,
            "r_squared": None,
            "decay_constant_std_error": None,
            "decay_constant_ci95_low": None,
            "decay_constant_ci95_high": None,
        }

    x = days[positive_mask].to_numpy(dtype=float)
    log_y = np.log(values[positive_mask].to_numpy(dtype=float))
    details = _linear_fit_details(pd.Series(x), pd.Series(log_y))
    if details["slope"] is None or details["intercept"] is None:
        return {
            "decay_constant": None,
            "initial_value": None,
            "r_squared": None,
            "decay_constant_std_error": None,
            "decay_constant_ci95_low": None,
            "decay_constant_ci95_high": None,
        }

    return {
        "decay_constant": details["slope"],
        "initial_value": _safe_float(np.exp(float(details["intercept"]))),
        "r_squared": details["r_squared"],
        "decay_constant_std_error": details["slope_std_error"],
        "decay_constant_ci95_low": details["slope_ci95_low"],
        "decay_constant_ci95_high": details["slope_ci95_high"],
    }


def _series_decay_metrics(time_s: pd.Series, value_s: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(value_s, errors="coerce")
    valid = values.notna()
    fit_mask = _fit_mask(values)
    if int(valid.sum()) == 0:
        return {
            "valid_points": 0,
            "fit_points": 0,
            "zero_excluded_points": 0,
            "start_value": None,
            "end_value": None,
            "mean_value": None,
            "min_value": None,
            "max_value": None,
            "absolute_change": None,
            "percent_change": None,
            "elapsed_days": None,
            "simple_change_per_day": None,
            "linear_slope_per_day": None,
            "linear_decay_rate_per_day": None,
            "linear_fit_r_squared": None,
            "linear_residual_std_error": None,
            "linear_slope_std_error": None,
            "linear_slope_ci95_low": None,
            "linear_slope_ci95_high": None,
            "linear_decay_rate_ci95_low": None,
            "linear_decay_rate_ci95_high": None,
            "exp_decay_constant_per_day": None,
            "exp_decay_constant_std_error": None,
            "exp_decay_constant_ci95_low": None,
            "exp_decay_constant_ci95_high": None,
            "exp_decay_rate_pct_per_day": None,
            "exp_half_life_days": None,
            "exp_fit_r_squared_log_space": None,
        }

    time_valid = pd.to_datetime(time_s[valid]).reset_index(drop=True)
    values_valid = values[valid].reset_index(drop=True).astype(float)
    days = _time_days(time_valid)
    start_value = _safe_float(values_valid.iloc[0])
    end_value = _safe_float(values_valid.iloc[-1])
    elapsed_days = _safe_float(days.iloc[-1]) if not days.empty else None
    abs_change = None if start_value is None or end_value is None else _safe_float(end_value - start_value)
    pct_change = None
    if start_value not in (None, 0.0) and abs_change is not None:
        pct_change = _safe_float((abs_change / start_value) * 100.0)
    simple_change = None
    if elapsed_days not in (None, 0.0) and abs_change is not None:
        simple_change = _safe_float(abs_change / elapsed_days)

    fit_time = pd.to_datetime(time_s[fit_mask]).reset_index(drop=True)
    fit_values = values[fit_mask].reset_index(drop=True).astype(float)
    fit_days = _time_days(fit_time)
    linear = _linear_fit_details(fit_days, fit_values)
    exp = _exp_fit_details(fit_days, fit_values)

    exp_half_life = None
    exp_decay_pct = None
    if exp["decay_constant"] is not None:
        exp_decay_pct = _safe_float((1.0 - float(np.exp(float(exp["decay_constant"])))) * 100.0)
        if float(exp["decay_constant"]) < 0:
            exp_half_life = _safe_float(float(np.log(2.0) / -float(exp["decay_constant"])))

    return {
        "valid_points": int(valid.sum()),
        "fit_points": int(fit_mask.sum()),
        "zero_excluded_points": int(valid.sum() - fit_mask.sum()),
        "start_value": start_value,
        "end_value": end_value,
        "mean_value": _safe_float(values_valid.mean()),
        "min_value": _safe_float(values_valid.min()),
        "max_value": _safe_float(values_valid.max()),
        "absolute_change": abs_change,
        "percent_change": pct_change,
        "elapsed_days": elapsed_days,
        "simple_change_per_day": simple_change,
        "linear_slope_per_day": linear["slope"],
        "linear_decay_rate_per_day": None if linear["slope"] is None else _safe_float(-float(linear["slope"])),
        "linear_fit_r_squared": linear["r_squared"],
        "linear_residual_std_error": linear["residual_std_error"],
        "linear_slope_std_error": linear["slope_std_error"],
        "linear_slope_ci95_low": linear["slope_ci95_low"],
        "linear_slope_ci95_high": linear["slope_ci95_high"],
        "linear_decay_rate_ci95_low": None if linear["slope_ci95_high"] is None else _safe_float(-float(linear["slope_ci95_high"])),
        "linear_decay_rate_ci95_high": None if linear["slope_ci95_low"] is None else _safe_float(-float(linear["slope_ci95_low"])),
        "exp_decay_constant_per_day": exp["decay_constant"],
        "exp_decay_constant_std_error": exp["decay_constant_std_error"],
        "exp_decay_constant_ci95_low": exp["decay_constant_ci95_low"],
        "exp_decay_constant_ci95_high": exp["decay_constant_ci95_high"],
        "exp_decay_rate_pct_per_day": exp_decay_pct,
        "exp_half_life_days": exp_half_life,
        "exp_fit_r_squared_log_space": exp["r_squared"],
    }


def _heater_ids_for_train(df: pd.DataFrame, train: str) -> list[str]:
    heater_ids = []
    for col in df.columns:
        if col.startswith("HTC_") and col.endswith(train):
            heater_ids.append(col.split("_", maxsplit=1)[1])
    return sorted(heater_ids, key=lambda hx: int(hx[:-1]))


def build_heater_regime_analysis(
    heater_df: pd.DataFrame,
    *,
    include_off_regimes: bool = True,
) -> dict[str, Any]:
    df = heater_df.copy()
    if "Time" not in df.columns:
        raise ValueError("heater_df must contain a Time column.")
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    train_regimes: list[dict[str, Any]] = []
    heater_regimes: list[dict[str, Any]] = []
    heater_metrics: list[dict[str, Any]] = []

    for train in cdata.TRAINS:
        regime_id, on_state, threshold = cdata._train_regimes(df, train)
        train_outlet = df[cdata._columns_for_train(df, "OUTLET_TEMP", train)].mean(axis=1, skipna=True)
        train_htc = df[cdata._columns_for_train(df, "HTC", train)].mean(axis=1, skipna=True)
        heater_ids = _heater_ids_for_train(df, train)

        for rid in sorted(x for x in regime_id.dropna().unique() if int(x) >= 0):
            mask = regime_id == rid
            regime_frame = df.loc[mask].copy()
            if regime_frame.empty:
                continue
            is_on = bool(on_state.loc[mask].iloc[0])
            if not include_off_regimes and not is_on:
                continue

            start_time = regime_frame["Time"].iloc[0]
            stop_time = regime_frame["Time"].iloc[-1]
            elapsed_days = _safe_float((stop_time - start_time).total_seconds() / 86400.0)
            regime_summary = {
                "train": train,
                "regime_id": int(rid),
                "regime_state": "on" if is_on else "off",
                "is_on": is_on,
                "threshold": _safe_float(threshold),
                "start_time": start_time,
                "stop_time": stop_time,
                "elapsed_days": elapsed_days,
                "point_count": int(len(regime_frame)),
                "train_outlet_mean": _safe_float(train_outlet.loc[mask].mean()),
                "train_htc_mean": _safe_float(train_htc.loc[mask].mean()),
            }
            train_regimes.append(regime_summary)

        for heater_id in heater_ids:
            htc_col = f"HTC_{heater_id}"
            out_col = f"OUTLET_TEMP_{heater_id}"
            heater_regime_id, heater_on_state, heater_threshold = cdata._heater_regimes(df, heater_id)
            for heater_rid in sorted(x for x in heater_regime_id.dropna().unique() if int(x) >= 0):
                mask = heater_regime_id == heater_rid
                regime_frame = df.loc[mask].copy()
                if regime_frame.empty:
                    continue
                is_on = bool(heater_on_state.loc[mask].iloc[0])
                if not include_off_regimes and not is_on:
                    continue

                start_time = regime_frame["Time"].iloc[0]
                stop_time = regime_frame["Time"].iloc[-1]
                heater_regime_summary = {
                    "train": train,
                    "heater_id": heater_id,
                    "heater_number": int(heater_id[:-1]),
                    "heater_regime_id": int(heater_rid),
                    "regime_state": "on" if is_on else "off",
                    "is_on": is_on,
                    "threshold": _safe_float(heater_threshold),
                    "start_time": start_time,
                    "stop_time": stop_time,
                    "elapsed_days": _safe_float((stop_time - start_time).total_seconds() / 86400.0),
                    "point_count": int(len(regime_frame)),
                    "htc_column": htc_col,
                    "outlet_temp_column": out_col,
                }
                heater_regimes.append(heater_regime_summary)

                heater_metric = dict(heater_regime_summary)
                heater_metric.update(
                    {
                        f"htc_{key}": value
                        for key, value in _series_decay_metrics(regime_frame["Time"], regime_frame[htc_col]).items()
                    }
                )
                heater_metric.update(
                    {
                        f"outlet_temp_{key}": value
                        for key, value in _series_decay_metrics(regime_frame["Time"], regime_frame[out_col]).items()
                    }
                )
                heater_metrics.append(heater_metric)

    operating_regimes = [row for row in heater_regimes if row["is_on"]]
    operating_metrics = [row for row in heater_metrics if row["is_on"]]

    return {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "include_off_regimes": include_off_regimes,
        "train_regimes": _pythonize(train_regimes),
        "heater_regimes": _pythonize(heater_regimes),
        "heater_regime_metrics": _pythonize(heater_metrics),
        "operating_regimes": _pythonize(operating_regimes),
        "operating_regime_metrics": _pythonize(operating_metrics),
        "summary": {
            "train_count": len(cdata.TRAINS),
            "train_regime_count": len(train_regimes),
            "heater_regime_count": len(heater_regimes),
            "operating_regime_count": len(operating_regimes),
            "heater_regime_metric_count": len(heater_metrics),
            "operating_heater_regime_metric_count": len(operating_metrics),
        },
    }


def build_heater_regime_analysis_from_bundle(
    bundle_filename: str = "cleaned_data.json",
    *,
    include_off_regimes: bool = True,
) -> dict[str, Any]:
    bundle = load_cleaned_json(bundle_filename)
    heater_records = bundle.get("datasets", {}).get("heater_records", [])
    heater_df = _to_frame(heater_records)
    return build_heater_regime_analysis(heater_df, include_off_regimes=include_off_regimes)


def write_heater_regime_analysis(
    analysis: dict[str, Any],
    *,
    json_filename: str = "heater_regime_analysis.json",
    csv_filename: str = "heater_regime_metrics.csv",
) -> OutputPaths:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    json_path = DATA_PROCESSED_DIR / json_filename
    csv_path = DATA_PROCESSED_DIR / csv_filename

    json_path.write_text(json.dumps(_pythonize(analysis), ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(analysis["heater_regime_metrics"]).to_csv(csv_path, index=False)
    return OutputPaths(json_path=json_path, csv_path=csv_path)


def attach_heater_regime_analysis_to_bundle(
    analysis: dict[str, Any],
    *,
    bundle_filename: str = "cleaned_data.json",
    plot_paths: list[Path] | None = None,
) -> Path:
    bundle_path = DATA_PROCESSED_DIR / bundle_filename
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    analysis_block = dict(bundle.get("analysis", {}))
    analysis_block["heater_regime_decay"] = _pythonize(analysis)
    if plot_paths is not None:
        analysis_block["heater_regime_plot_paths"] = [str(path) for path in plot_paths]
        analysis_block["heater_regime_plot_index"] = {
            path.stem.replace("heater_", "").replace("_regimes_decay", ""): str(path) for path in plot_paths
        }
    bundle["analysis"] = analysis_block

    bundle_path.write_text(json.dumps(_pythonize(bundle), ensure_ascii=False, indent=2), encoding="utf-8")
    return bundle_path


def plot_heater_regime_panels(
    heater_df: pd.DataFrame,
    *,
    output_dir: Path | None = None,
) -> list[Path]:
    if "Time" not in heater_df.columns:
        return []

    _safe_mpl_setup()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = heater_df.copy()
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).sort_values("Time").reset_index(drop=True)

    target_dir = output_dir or (PROJECT_ROOT / "plots" / "heater_regimes")
    target_dir.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for heater_id in cdata.TARGET_HEATER_IDS:
        htc_col = f"HTC_{heater_id}"
        out_col = f"OUTLET_TEMP_{heater_id}"
        if htc_col not in df.columns or out_col not in df.columns:
            continue

        regime_id, on_state, threshold = cdata._heater_regimes(df, heater_id)

        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        t = df["Time"]
        htc_series = pd.to_numeric(df[htc_col], errors="coerce")
        outlet_series = pd.to_numeric(df[out_col], errors="coerce")

        for rid in sorted(x for x in regime_id.dropna().unique() if int(x) >= 0):
            mask = regime_id == rid
            if not mask.any():
                continue
            start = t.loc[mask].iloc[0]
            stop = t.loc[mask].iloc[-1]
            color = "#e8f5e9" if bool(on_state.loc[mask].iloc[0]) else "#f3f3f3"
            for ax in axes:
                ax.axvspan(start, stop, color=color, alpha=0.6, linewidth=0)

            if bool(on_state.loc[mask].iloc[0]):
                htc_fit = _linear_fit_series(t.loc[mask], htc_series.loc[mask])
                if htc_fit["fit"].notna().sum() >= 3:
                    axes[0].plot(t.loc[mask], htc_fit["fit"], color="#111111", linestyle="--", linewidth=1.0)
                    if htc_fit["lower"].notna().sum() >= 3 and htc_fit["upper"].notna().sum() >= 3:
                        axes[0].fill_between(
                            t.loc[mask],
                            htc_fit["lower"],
                            htc_fit["upper"],
                            color="#111111",
                            alpha=0.12,
                        )
                outlet_fit = _linear_fit_series(t.loc[mask], outlet_series.loc[mask])
                if outlet_fit["fit"].notna().sum() >= 3:
                    axes[1].plot(t.loc[mask], outlet_fit["fit"], color="#111111", linestyle="--", linewidth=1.0)
                    if outlet_fit["lower"].notna().sum() >= 3 and outlet_fit["upper"].notna().sum() >= 3:
                        axes[1].fill_between(
                            t.loc[mask],
                            outlet_fit["lower"],
                            outlet_fit["upper"],
                            color="#111111",
                            alpha=0.12,
                        )

        axes[0].plot(t, htc_series, color="#1f77b4", linewidth=1.2)
        axes[0].set_ylabel("HTC")
        axes[0].set_title(f"Heater {heater_id}: HTC by Heater Regime")
        axes[0].grid(alpha=0.25)

        axes[1].plot(t, outlet_series, color="#d62728", linewidth=1.2)
        if threshold is not None and np.isfinite(threshold):
            axes[1].axhline(float(threshold), color="#555555", linestyle=":", linewidth=1.0)
        axes[1].set_ylabel("Outlet Temp")
        axes[1].set_title(f"Heater {heater_id}: Outlet Temperature by Heater Regime")
        axes[1].set_xlabel("Time")
        axes[1].grid(alpha=0.25)

        fig.suptitle(cdata.HEAT_EXCHANGER_NAME_MAP.get(heater_id, heater_id), fontsize=14, y=0.995)
        fig.tight_layout()
        out = target_dir / f"heater_{heater_id}_regimes_decay.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        paths.append(out)

    return paths


def plot_heater_regime_panels_from_bundle(
    bundle_filename: str = "cleaned_data.json",
    *,
    output_dir: Path | None = None,
) -> list[Path]:
    bundle = load_cleaned_json(bundle_filename)
    heater_df = _to_frame(bundle.get("datasets", {}).get("heater_records", []))
    return plot_heater_regime_panels(heater_df, output_dir=output_dir)


def run_heater_regime_analysis(
    bundle_filename: str = "cleaned_data.json",
    *,
    include_off_regimes: bool = True,
    json_filename: str = "heater_regime_analysis.json",
    csv_filename: str = "heater_regime_metrics.csv",
) -> dict[str, Any]:
    analysis = build_heater_regime_analysis_from_bundle(
        bundle_filename=bundle_filename,
        include_off_regimes=include_off_regimes,
    )
    paths = write_heater_regime_analysis(
        analysis,
        json_filename=json_filename,
        csv_filename=csv_filename,
    )
    summary = dict(analysis["summary"])
    summary["json_path"] = str(paths.json_path)
    summary["csv_path"] = str(paths.csv_path)
    return summary
