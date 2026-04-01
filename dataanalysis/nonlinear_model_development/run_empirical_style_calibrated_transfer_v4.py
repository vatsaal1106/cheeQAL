"""Empirical-style calibrated transfer v4.

- Reuses empirical 16A feature selections/parameter bundle as modeling backbone.
- Builds gradient-boosting nonlinear base models (trained on 16A regimes).
- Applies per-heater calibration layers to improve transferability.
- Produces the same averaged-decay plot style as empirical workflow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from alumina_optimisation.data_structs import get_train_df
from dataanalysis.empirical_model_development.run_empirical_16A import (
    HEATER_IDS,
    _load_shared_inputs,
    _plot_combined_htc_decay_avg,
    _plot_multi_heater_panel_avg,
    _prepare_acid_history,
    _prepare_heater_dataset,
)


OUTPUT_DIR = PROJECT_ROOT / "dataanalysis" / "nonlinear_model_development" / "restart_calibrated_transfer_v4"
PLOT_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BASE_HEATER_ID = "16A"
CALIBRATION_FEATURES_CANDIDATE = [
    "outlet_temp_start_value",
    "days_since_last_acid_shot",
    "combined_pump_flow_per_train",
    "plant_avg_liquor_solids_g_l",
]
MAXHT_FEATURE_POOL = [
    "actual_start_value",
    "outlet_temp_start_value",
    "combined_pump_flow_per_train",
    "plant_avg_liquor_solids_g_l",
    "maxht_dose",
    "plant_avg_liquor_to_silica_ratio",
    "plant_avg_liquor_caustic_ratio",
    "shot_volume_kl",
    "acid_shot_concentration_t_per_kl",
    "acid_shot_count_lookback",
    "acid_shot_volume_kl_lookback",
    "days_since_last_acid_shot",
    "mean_shot_duration_h_lookback",
]

GB_GRID = [
    {"n_estimators": 120, "max_depth": 2, "learning_rate": 0.05, "subsample": 0.9},
    {"n_estimators": 240, "max_depth": 2, "learning_rate": 0.03, "subsample": 0.9},
    {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8},
]


def _safe_num(df: pd.DataFrame, cols: list[str], medians: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    out = pd.DataFrame(index=df.index)
    meds: dict[str, float] = {} if medians is None else dict(medians)
    for c in cols:
        s = pd.to_numeric(df.get(c), errors="coerce")
        if medians is None:
            m = float(s.median()) if pd.notna(s.median()) else 0.0
            meds[c] = m
        else:
            m = meds.get(c, 0.0)
        out[c] = s.fillna(m)
    return out, meds


def _r2(a: pd.Series, p: pd.Series) -> float:
    aa = pd.to_numeric(a, errors="coerce")
    pp = pd.to_numeric(p, errors="coerce")
    m = aa.notna() & pp.notna()
    if int(m.sum()) < 2:
        return float("nan")
    return float(r2_score(aa.loc[m], pp.loc[m]))


def _mae(a: pd.Series, p: pd.Series) -> float:
    aa = pd.to_numeric(a, errors="coerce")
    pp = pd.to_numeric(p, errors="coerce")
    m = aa.notna() & pp.notna()
    if int(m.sum()) < 1:
        return float("nan")
    return float(mean_absolute_error(aa.loc[m], pp.loc[m]))


def _parse_feature_list(s: str) -> list[str]:
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _pca_rank_variables(train_df: pd.DataFrame, pool: list[str], top_k: int = 6) -> list[str]:
    x, _ = _safe_num(train_df, pool)
    z = x.copy()
    for c in z.columns:
        sd = float(z[c].std(ddof=0))
        if abs(sd) < 1e-9:
            sd = 1.0
        z[c] = (z[c] - float(z[c].mean())) / sd
    max_comp = max(1, min(len(pool), len(z) - 1))
    pca = PCA(n_components=max_comp, svd_solver="full")
    pca.fit(z.to_numpy(dtype=float))
    cum = np.cumsum(pca.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cum, 0.95) + 1)
    n_keep = max(1, min(n_keep, max_comp))
    load = np.abs(pca.components_[:n_keep, :]).T
    w = pca.explained_variance_ratio_[:n_keep]
    score = load @ w
    ranked = sorted(zip(pool, score), key=lambda kv: kv[1], reverse=True)
    return [n for n, _ in ranked[: max(3, min(top_k, len(ranked)))]]


class GBBaseModel:
    def __init__(self, features: list[str], target_transform: str):
        self.features = list(features)
        self.target_transform = target_transform
        self.medians: dict[str, float] = {}
        self.params: dict[str, float | int] = {}
        self.model: GradientBoostingRegressor | None = None
        self.train_r2: float = float("nan")

    def _transform_y(self, y: pd.Series) -> np.ndarray:
        yy = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        if self.target_transform == "log1p_pos":
            return np.log1p(np.clip(yy, a_min=0.0, a_max=None))
        if self.target_transform == "signed_log1p":
            return np.sign(yy) * np.log1p(np.abs(yy))
        return yy

    def _inverse_y(self, y: np.ndarray) -> np.ndarray:
        if self.target_transform == "log1p_pos":
            return np.expm1(y)
        if self.target_transform == "signed_log1p":
            return np.sign(y) * (np.expm1(np.abs(y)))
        return y

    def fit(self, df: pd.DataFrame, target_col: str) -> "GBBaseModel":
        y = pd.to_numeric(df[target_col], errors="coerce")
        m = y.notna()
        fit_df = df.loc[m].copy()
        y_fit = y.loc[m]

        x_fit, self.medians = _safe_num(fit_df, self.features)
        yt = self._transform_y(y_fit)

        n = len(fit_df)
        n_splits = min(5, n)
        best_cfg = GB_GRID[0]
        best_mae = float("inf")
        if n_splits >= 3:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            for cfg in GB_GRID:
                maes: list[float] = []
                for tr, te in cv.split(x_fit):
                    mdl = GradientBoostingRegressor(random_state=42, **cfg)
                    mdl.fit(x_fit.iloc[tr], yt[tr])
                    pred = self._inverse_y(mdl.predict(x_fit.iloc[te]))
                    maes.append(float(mean_absolute_error(y_fit.iloc[te], pred)))
                cur = float(np.mean(maes))
                if cur < best_mae:
                    best_mae = cur
                    best_cfg = cfg

        self.params = dict(best_cfg)
        self.model = GradientBoostingRegressor(random_state=42, **best_cfg)
        self.model.fit(x_fit, yt)
        self.train_r2 = _r2(y_fit, pd.Series(self._inverse_y(self.model.predict(x_fit)), index=x_fit.index))
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Model not fitted")
        x, _ = _safe_num(df, self.features, medians=self.medians)
        pred_t = self.model.predict(x)
        return pd.Series(self._inverse_y(pred_t), index=df.index, dtype=float)


class HeaterCalibrator:
    """Heater-level calibration using GB on base prediction + small process context."""

    def __init__(self):
        self.features: list[str] = []
        self.medians: dict[str, float] = {}
        self.model: GradientBoostingRegressor | None = None

    def fit(self, df: pd.DataFrame, actual_col: str, base_col: str) -> "HeaterCalibrator":
        work = df.copy()
        work["base_pred"] = pd.to_numeric(work[base_col], errors="coerce")
        keep = ["base_pred"] + [c for c in CALIBRATION_FEATURES_CANDIDATE if c in work.columns]
        y = pd.to_numeric(work[actual_col], errors="coerce")
        m = y.notna() & work["base_pred"].notna()
        fit_df = work.loc[m, keep].copy()
        y_fit = y.loc[m]

        x_fit, self.medians = _safe_num(fit_df, keep)
        self.features = keep

        self.model = GradientBoostingRegressor(
            n_estimators=120,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.9,
            random_state=42,
        )
        self.model.fit(x_fit, y_fit)
        return self

    def predict(self, df: pd.DataFrame, base_col: str) -> pd.Series:
        if self.model is None:
            raise RuntimeError("Calibrator not fitted")
        work = df.copy()
        work["base_pred"] = pd.to_numeric(work[base_col], errors="coerce")
        x, _ = _safe_num(work, self.features, medians=self.medians)
        return pd.Series(self.model.predict(x), index=df.index, dtype=float)


def main() -> None:
    bundle_csv = PROJECT_ROOT / "dataanalysis" / "empirical_model_development" / "16A_optimization_parameter_bundle.csv"
    bundle_json = PROJECT_ROOT / "dataanalysis" / "empirical_model_development" / "16A_optimization_parameter_bundle.json"
    if not bundle_csv.exists() or not bundle_json.exists():
        raise FileNotFoundError("Empirical parameter bundle files are required.")

    bundle = pd.read_csv(bundle_csv)
    start_features = _parse_feature_list(
        bundle.loc[bundle["model_name"] == "start_model", "selected_features"].iloc[0]
    )
    avg_features = _parse_feature_list(
        bundle.loc[bundle["model_name"] == "avg_slope_model", "selected_features"].iloc[0]
    )
    empirical_bundle = json.loads(bundle_json.read_text(encoding="utf-8"))

    regimes, u2_df, si_maxht, acid_df = _load_shared_inputs()
    acid_df = _prepare_acid_history(acid_df)

    heater_a_df = get_train_df("A")
    if heater_a_df.empty:
        raise ValueError("Could not load train A data")
    if "plant_avg_liquor_caustic_ratio" not in heater_a_df.columns:
        heater_a_df["plant_avg_liquor_caustic_ratio"] = np.nan
    process_context = heater_a_df[["Time", "plant_avg_liquor_caustic_ratio"]].copy().drop_duplicates(subset=["Time"])

    regime_by_heater: dict[str, pd.DataFrame] = {}
    heater_ts_by_id: dict[str, pd.DataFrame] = {}
    for heater_id in HEATER_IDS:
        heater_ts = heater_a_df[["Time", f"HTC_{heater_id}", f"OUTLET_TEMP_{heater_id}"]].copy()
        regime_df, _ = _prepare_heater_dataset(
            heater_id,
            regimes,
            u2_df,
            si_maxht,
            acid_df,
            heater_ts,
            process_context,
        )
        regime_df["avg_linear_slope_target"] = pd.to_numeric(regime_df["htc_linear_slope_per_day"], errors="coerce")
        regime_by_heater[heater_id] = regime_df
        heater_ts_by_id[heater_id] = heater_ts

    base_16 = regime_by_heater[BASE_HEATER_ID].copy()
    max_features = _pca_rank_variables(base_16, MAXHT_FEATURE_POOL, top_k=6)

    model_cfg = [
        ("start_model", "actual_start_value", start_features, "log1p_pos", "pred_start_htc_base", "pred_start_htc"),
        ("max_htc_model", "htc_max_value", max_features, "log1p_pos", "pred_max_htc_base", "pred_max_htc"),
        (
            "avg_slope_model",
            "avg_linear_slope_target",
            avg_features,
            "signed_log1p",
            "pred_avg_linear_slope_per_day_base",
            "pred_avg_linear_slope_per_day",
        ),
    ]

    base_models: dict[str, GBBaseModel] = {}
    model_rows: list[dict[str, object]] = []

    for name, target, feats, transform, _, _ in model_cfg:
        fit_df = base_16.loc[pd.to_numeric(base_16[target], errors="coerce").notna()].copy()
        model = GBBaseModel(features=feats, target_transform=transform).fit(fit_df, target)
        base_models[name] = model
        model_rows.append(
            {
                "model_name": name,
                "target_col": target,
                "selected_features": ", ".join(feats),
                "model_family": "GradientBoostingRegressor",
                "target_transform": transform,
                "best_params": json.dumps(model.params),
                "train_r2_on_16A": model.train_r2,
            }
        )

    pd.DataFrame(model_rows).to_csv(OUTPUT_DIR / "base_model_selection.csv", index=False)

    transfer_rows: list[dict[str, object]] = []
    plotted: dict[str, pd.DataFrame] = {}
    r2_plot: dict[str, tuple[float, float]] = {}

    per_heater_calibration: dict[str, dict[str, object]] = {}

    for heater_id in HEATER_IDS:
        out = regime_by_heater[heater_id].copy()
        per_heater_calibration[heater_id] = {}

        for name, target, _feats, _transform, base_col, cal_col in model_cfg:
            out[base_col] = base_models[name].predict(out)
            cal = HeaterCalibrator().fit(out, actual_col=target, base_col=base_col)
            out[cal_col] = cal.predict(out, base_col=base_col)
            per_heater_calibration[heater_id][name] = {
                "calibration_features": cal.features,
                "base_r2": _r2(out[target], out[base_col]),
                "calibrated_r2": _r2(out[target], out[cal_col]),
            }

        out["pred_avg_decay_slope_per_day"] = out["pred_avg_linear_slope_per_day"]

        start_base_r2 = _r2(out["actual_start_value"], out["pred_start_htc_base"])
        start_cal_r2 = _r2(out["actual_start_value"], out["pred_start_htc"])
        max_base_r2 = _r2(out["htc_max_value"], out["pred_max_htc_base"])
        max_cal_r2 = _r2(out["htc_max_value"], out["pred_max_htc"])
        slope_base_r2 = _r2(out["avg_linear_slope_target"], out["pred_avg_linear_slope_per_day_base"])
        slope_cal_r2 = _r2(out["avg_linear_slope_target"], out["pred_avg_linear_slope_per_day"])

        transfer_rows.append(
            {
                "heater_id": heater_id,
                "source_heater_id": BASE_HEATER_ID,
                "start_base_r2": start_base_r2,
                "start_calibrated_r2": start_cal_r2,
                "max_htc_base_r2": max_base_r2,
                "max_htc_calibrated_r2": max_cal_r2,
                "avg_slope_base_r2": slope_base_r2,
                "avg_slope_calibrated_r2": slope_cal_r2,
                "start_base_mae": _mae(out["actual_start_value"], out["pred_start_htc_base"]),
                "start_calibrated_mae": _mae(out["actual_start_value"], out["pred_start_htc"]),
                "max_htc_base_mae": _mae(out["htc_max_value"], out["pred_max_htc_base"]),
                "max_htc_calibrated_mae": _mae(out["htc_max_value"], out["pred_max_htc"]),
                "avg_slope_base_mae": _mae(out["avg_linear_slope_target"], out["pred_avg_linear_slope_per_day_base"]),
                "avg_slope_calibrated_mae": _mae(out["avg_linear_slope_target"], out["pred_avg_linear_slope_per_day"]),
                "n_regimes": int(len(out)),
            }
        )

        out.to_csv(OUTPUT_DIR / f"{heater_id}_calibrated_transfer_dataset.csv", index=False)
        plotted[heater_id] = out
        r2_plot[heater_id] = (start_cal_r2, slope_cal_r2)

        _plot_combined_htc_decay_avg(
            out,
            heater_ts_by_id[heater_id],
            heater_id,
            PLOT_DIR / f"{heater_id}_calibrated_transfer_decay_per_regime_avg.png",
            title_suffix=f"{BASE_HEATER_ID} GB + heater calibration",
            start_r_squared=start_cal_r2,
            slope_r_squared=slope_cal_r2,
        )

    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(OUTPUT_DIR / "heater_transferability_calibrated_v4.csv", index=False)

    _plot_multi_heater_panel_avg(
        plotted,
        heater_ts_by_id,
        PLOT_DIR / "train_A_calibrated_transfer_decay_panels_avg.png",
        title_suffix=f"{BASE_HEATER_ID} GB + heater calibration",
        r_squared_by_heater=r2_plot,
    )

    parameter_payload = {
        "source_heater": BASE_HEATER_ID,
        "empirical_reference_bundle": empirical_bundle,
        "base_models": [
            {
                "model_name": row["model_name"],
                "target_col": row["target_col"],
                "selected_features": row["selected_features"],
                "model_family": row["model_family"],
                "target_transform": row["target_transform"],
                "best_params": json.loads(row["best_params"]),
                "train_r2_on_16A": row["train_r2_on_16A"],
            }
            for row in model_rows
        ],
        "heater_calibration": per_heater_calibration,
    }
    (OUTPUT_DIR / "calibrated_transfer_parameter_bundle_v4.json").write_text(
        json.dumps(parameter_payload, indent=2),
        encoding="utf-8",
    )

    print("Calibrated transfer v4 complete.")
    print(f"Output dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
