"""Mechanistic-style nonlinear transfer model (v5).

This run keeps the empirical workflow structure but replaces black-box models with
explicit nonlinear basis equations that are process-informed and interpretable.

Outputs:
- explicit equation files (start / max_htc / avg_slope)
- transferability table (base + affine-calibrated)
- per-heater datasets with predictions
- same averaged-decay plot style as empirical model
- parameter bundle JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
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


OUTPUT_DIR = PROJECT_ROOT / "dataanalysis" / "nonlinear_model_development" / "restart_mechanistic_nonlinear_v5"
PLOT_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BASE_HEATER_ID = "16A"
PVAL_THRESHOLD = 0.20
ALPHA_GRID = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0, 100.0]


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _safe(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    s = _to_num(df.get(col, pd.Series(index=df.index, dtype=float)))
    med = float(s.median()) if pd.notna(s.median()) else default
    return s.fillna(med)


def _r2(a: pd.Series, p: pd.Series) -> float:
    aa = _to_num(a)
    pp = _to_num(p)
    m = aa.notna() & pp.notna()
    if int(m.sum()) < 2:
        return float("nan")
    return float(r2_score(aa.loc[m], pp.loc[m]))


def _mae(a: pd.Series, p: pd.Series) -> float:
    aa = _to_num(a)
    pp = _to_num(p)
    m = aa.notna() & pp.notna()
    if int(m.sum()) < 1:
        return float("nan")
    return float(mean_absolute_error(aa.loc[m], pp.loc[m]))


def _ridge_closed_form(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    n = x.shape[1]
    reg = np.eye(n) * alpha
    reg[0, 0] = 0.0  # do not penalise intercept
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def _mean_profile_over_run(days: pd.Series, fn) -> np.ndarray:
    day_counts = np.clip(np.rint(_to_num(days).to_numpy(dtype=float)), a_min=1.0, a_max=None).astype(int)
    out = np.zeros(len(day_counts), dtype=float)
    for i, n_days in enumerate(day_counts):
        run_days = np.arange(1, int(n_days) + 1, dtype=float)
        out[i] = float(np.mean(fn(run_days)))
    return out


class MechanisticEquationModel:
    def __init__(self, model_name: str, target_col: str, target_transform: str):
        self.model_name = model_name
        self.target_col = target_col
        self.target_transform = target_transform
        self.term_names: list[str] = []
        self.keep_names: list[str] = []
        self.coef_: np.ndarray | None = None
        self.alpha: float = 0.0
        self.y_t_min: float | None = None
        self.y_t_max: float | None = None

    def _transform_y(self, y: pd.Series) -> np.ndarray:
        yy = _to_num(y).to_numpy(dtype=float)
        if self.target_transform == "log1p_pos":
            return np.log1p(np.clip(yy, a_min=0.0, a_max=None))
        if self.target_transform == "signed_log1p":
            return np.sign(yy) * np.log1p(np.abs(yy))
        return yy

    def _inverse_y(self, y_t: np.ndarray) -> np.ndarray:
        if self.target_transform == "log1p_pos":
            return np.expm1(y_t)
        if self.target_transform == "signed_log1p":
            return np.sign(y_t) * (np.expm1(np.abs(y_t)))
        return y_t

    def _build_terms(self, df: pd.DataFrame) -> pd.DataFrame:
        # Process-informed nonlinear basis terms.
        t_out = _safe(df, "outlet_temp_start_value")
        flow = _safe(df, "combined_pump_flow_per_train")
        solids = _safe(df, "plant_avg_liquor_solids_g_l")
        silica = _safe(df, "plant_avg_liquor_to_silica_ratio")
        dose = _safe(df, "maxht_dose")
        days = _safe(df, "days_since_last_acid_shot")
        shot_vol = _safe(df, "shot_volume_kl")
        acid_c = _safe(df, "acid_shot_concentration_t_per_kl")
        acid_t = _safe(df, "mean_acid_shot_temp_c_lookback")
        shot_dur = _safe(df, "mean_shot_duration_h_lookback")
        start_htc = _safe(df, "actual_start_value")
        elapsed_days = _safe(df, "elapsed_days")
        days_clip = np.clip(days.to_numpy(dtype=float), a_min=0.0, a_max=None)
        exp_decay = np.exp(-days_clip / 30.0)

        basis = pd.DataFrame(index=df.index)
        basis["const"] = 1.0

        if self.model_name == "start_model":
            basis["temp_k"] = t_out + 273.15
            basis["flow"] = flow
            basis["solids"] = solids
            basis["acid_strength"] = acid_c * shot_vol
            basis["acid_temp"] = acid_t
            basis["exp_days"] = exp_decay
            basis["log_days"] = np.log1p(days_clip)
            basis["flow_x_solids"] = flow * solids
            basis["acid_strength_x_exp_days"] = basis["acid_strength"] * basis["exp_days"]

        elif self.model_name == "max_htc_model":
            basis["temp_k"] = t_out + 273.15
            basis["flow"] = flow
            basis["solids"] = solids
            basis["silica_ratio"] = silica
            basis["acid_strength"] = acid_c * shot_vol
            basis["dose"] = dose
            basis["exp_days"] = exp_decay

        elif self.model_name == "avg_slope_model":
            valid_flow = flow[flow >= 100.0]
            flow_clean = flow.where(flow >= 100.0, float(valid_flow.median()) if not valid_flow.empty else float(flow.median()))
            solids_cap = float(np.nanquantile(solids.to_numpy(dtype=float), 0.95))
            solids_clean = solids.clip(upper=solids_cap)
            log_days_avg = _mean_profile_over_run(elapsed_days, np.log1p)
            exp_days_avg = _mean_profile_over_run(elapsed_days, lambda d: np.exp(-d / 30.0))
            basis["dose"] = dose
            basis["log_dose"] = np.log1p(np.clip(dose, a_min=0.0, a_max=None))
            basis["flow"] = flow_clean
            basis["solids"] = solids_clean
            basis["silica_ratio"] = silica
            basis["log_days"] = log_days_avg
            basis["exp_days"] = exp_days_avg
            basis["shot_dur"] = shot_dur
            basis["dose_x_silica"] = basis["dose"] * basis["silica_ratio"]
            basis["flow_x_solids"] = basis["flow"] * basis["solids"]

        else:
            raise ValueError(f"Unknown model_name: {self.model_name}")

        for c in basis.columns:
            s = _to_num(basis[c])
            med = float(s.median()) if pd.notna(s.median()) else 0.0
            basis[c] = s.fillna(med)
        return basis

    def fit(self, df: pd.DataFrame) -> "MechanisticEquationModel":
        y = _to_num(df[self.target_col])
        mask = y.notna()
        fit_df = df.loc[mask].copy()
        y_raw = y.loc[mask]
        y_t = self._transform_y(y_raw)

        self.y_t_min = float(np.nanquantile(y_t, 0.01))
        self.y_t_max = float(np.nanquantile(y_t, 0.99))

        x = self._build_terms(fit_df)

        # Significance pruning on OLS (unpenalised), keeping at least 3 non-const terms.
        keep = [c for c in x.columns if c != "const"]
        while keep:
            cur = sm.OLS(y_t, x[["const", *keep]]).fit()
            pvals = cur.pvalues.drop(labels="const", errors="ignore").replace([np.inf, -np.inf], np.nan).dropna()
            if pvals.empty:
                break
            worst_name = str(pvals.idxmax())
            worst_p = float(pvals.max())
            if worst_p <= PVAL_THRESHOLD or len(keep) <= 3:
                break
            if worst_name in keep:
                keep.remove(worst_name)
            else:
                break

        self.keep_names = ["const", *keep]
        x_keep = x[self.keep_names].to_numpy(dtype=float)

        # Alpha via CV MAE on original target scale.
        n = len(fit_df)
        best_alpha = ALPHA_GRID[0]
        best_mae = float("inf")
        if n >= 6:
            cv = KFold(n_splits=min(5, n), shuffle=True, random_state=42)
            for a in ALPHA_GRID:
                maes: list[float] = []
                for tr, te in cv.split(x_keep):
                    beta = _ridge_closed_form(x_keep[tr], y_t[tr], a)
                    pred_t = x_keep[te] @ beta
                    pred = self._inverse_y(pred_t)
                    maes.append(float(mean_absolute_error(y_raw.iloc[te], pred)))
                cur = float(np.mean(maes))
                if cur < best_mae:
                    best_mae = cur
                    best_alpha = a

        self.alpha = float(best_alpha)
        self.coef_ = _ridge_closed_form(x_keep, y_t, self.alpha)
        self.term_names = self.keep_names
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if self.coef_ is None:
            raise RuntimeError("Model not fitted")
        x = self._build_terms(df)[self.keep_names].to_numpy(dtype=float)
        pred_t = x @ self.coef_
        if self.y_t_min is not None and self.y_t_max is not None:
            pred_t = np.clip(pred_t, self.y_t_min, self.y_t_max)
        pred = self._inverse_y(pred_t)
        return pd.Series(pred, index=df.index, dtype=float)

    def equation_text(self, train_r2: float) -> str:
        assert self.coef_ is not None
        lines = [
            f"{self.model_name} mechanistic nonlinear equation",
            "",
            f"target = {self.target_col}",
            f"target_transform = {self.target_transform}",
            f"ridge_alpha = {self.alpha}",
            "",
            "Working equation on transformed target:",
            f"  y_t = {float(self.coef_[0]):.10f}",
        ]
        for name, coef in zip(self.term_names[1:], self.coef_[1:]):
            sign = "+" if coef >= 0 else "-"
            lines.append(f"      {sign} {abs(float(coef)):.10f} * ({name})")
        lines += [
            "",
            "Inverse transform:",
            "  log1p_pos: y = exp(y_t) - 1",
            "  signed_log1p: y = sign(y_t) * (exp(|y_t|) - 1)",
            "",
            f"R^2 on {BASE_HEATER_ID} train = {train_r2:.4f}",
        ]
        return "\n".join(lines) + "\n"


class AffineCalibrator:
    def __init__(self):
        self.a0: float = 0.0
        self.a1: float = 1.0

    def fit(self, actual: pd.Series, base_pred: pd.Series) -> "AffineCalibrator":
        y = _to_num(actual)
        x = _to_num(base_pred)
        m = y.notna() & x.notna()
        if int(m.sum()) < 2:
            self.a0, self.a1 = 0.0, 1.0
            return self
        xx = x.loc[m].to_numpy(dtype=float)
        yy = y.loc[m].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(xx), dtype=float), xx])
        beta = np.linalg.lstsq(X, yy, rcond=None)[0]
        self.a0 = float(beta[0])
        self.a1 = float(beta[1])
        return self

    def predict(self, base_pred: pd.Series) -> pd.Series:
        x = _to_num(base_pred)
        return self.a0 + self.a1 * x


def main() -> None:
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
        regime_df["avg_linear_slope_target"] = _to_num(regime_df["htc_linear_slope_per_day"])
        regime_df["avg_decay_slope_target"] = regime_df["avg_linear_slope_target"].clip(upper=0.0)
        regime_by_heater[heater_id] = regime_df
        heater_ts_by_id[heater_id] = heater_ts

    base_df = regime_by_heater[BASE_HEATER_ID].copy()

    configs = [
        ("start_model", "actual_start_value", "log1p_pos", "pred_start_htc_base", "pred_start_htc"),
        ("max_htc_model", "htc_max_value", "log1p_pos", "pred_max_htc_base", "pred_max_htc"),
        (
            "avg_slope_model",
            "avg_decay_slope_target",
            "signed_log1p",
            "pred_avg_linear_slope_per_day_base",
            "pred_avg_linear_slope_per_day",
        ),
    ]

    models: dict[str, MechanisticEquationModel] = {}
    model_rows: list[dict[str, object]] = []

    for name, target, transform, _base_col, _cal_col in configs:
        fit_df = base_df.loc[_to_num(base_df[target]).notna()].copy()
        model = MechanisticEquationModel(name, target, transform).fit(fit_df)
        train_pred = model.predict(fit_df)
        train_r2 = _r2(fit_df[target], train_pred)

        models[name] = model
        model_rows.append(
            {
                "model_name": name,
                "target_col": target,
                "target_transform": transform,
                "ridge_alpha": model.alpha,
                "equation_terms": ", ".join(model.term_names),
                "train_r2_on_16A": train_r2,
            }
        )
        (OUTPUT_DIR / f"{name}_equation.txt").write_text(model.equation_text(train_r2), encoding="utf-8")

    pd.DataFrame(model_rows).to_csv(OUTPUT_DIR / "mechanistic_model_selection.csv", index=False)

    transfer_rows: list[dict[str, object]] = []
    panel_payload: dict[str, pd.DataFrame] = {}
    r2_plot: dict[str, tuple[float, float]] = {}

    calibrator_payload: dict[str, dict[str, object]] = {}

    for heater_id in HEATER_IDS:
        out = regime_by_heater[heater_id].copy()
        calibrator_payload[heater_id] = {}

        for name, target, _transform, base_col, cal_col in configs:
            out[base_col] = models[name].predict(out)
            cal = AffineCalibrator().fit(out[target], out[base_col])
            out[cal_col] = cal.predict(out[base_col])
            if name == "avg_slope_model":
                out[base_col] = _to_num(out[base_col]).clip(upper=0.0)
                out[cal_col] = _to_num(out[cal_col]).clip(upper=0.0)
            calibrator_payload[heater_id][name] = {
                "a0": cal.a0,
                "a1": cal.a1,
                "base_r2": _r2(out[target], out[base_col]),
                "calibrated_r2": _r2(out[target], out[cal_col]),
            }

        out["pred_avg_decay_slope_per_day"] = _to_num(out["pred_avg_linear_slope_per_day"]).clip(upper=0.0)

        start_base_r2 = _r2(out["actual_start_value"], out["pred_start_htc_base"])
        start_cal_r2 = _r2(out["actual_start_value"], out["pred_start_htc"])
        max_base_r2 = _r2(out["htc_max_value"], out["pred_max_htc_base"])
        max_cal_r2 = _r2(out["htc_max_value"], out["pred_max_htc"])
        slope_base_r2 = _r2(out["avg_decay_slope_target"], out["pred_avg_linear_slope_per_day_base"])
        slope_cal_r2 = _r2(out["avg_decay_slope_target"], out["pred_avg_linear_slope_per_day"])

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
                "avg_slope_base_mae": _mae(out["avg_decay_slope_target"], out["pred_avg_linear_slope_per_day_base"]),
                "avg_slope_calibrated_mae": _mae(out["avg_decay_slope_target"], out["pred_avg_linear_slope_per_day"]),
                "n_regimes": int(len(out)),
            }
        )

        out.to_csv(OUTPUT_DIR / f"{heater_id}_mechanistic_transfer_dataset.csv", index=False)
        panel_payload[heater_id] = out
        r2_plot[heater_id] = (start_cal_r2, slope_cal_r2)

        _plot_combined_htc_decay_avg(
            out,
            heater_ts_by_id[heater_id],
            heater_id,
            PLOT_DIR / f"{heater_id}_mechanistic_transfer_decay_per_regime_avg.png",
            title_suffix=f"{BASE_HEATER_ID} mechanistic nonlinear + affine calibration",
            start_r_squared=start_cal_r2,
            slope_r_squared=slope_cal_r2,
        )

    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(OUTPUT_DIR / "heater_transferability_mechanistic_v5.csv", index=False)

    _plot_multi_heater_panel_avg(
        panel_payload,
        heater_ts_by_id,
        PLOT_DIR / "train_A_mechanistic_transfer_decay_panels_avg.png",
        title_suffix=f"{BASE_HEATER_ID} mechanistic nonlinear + affine calibration",
        r_squared_by_heater=r2_plot,
    )

    param_payload = {
        "source_heater": BASE_HEATER_ID,
        "models": {
            row["model_name"]: {
                "target_col": row["target_col"],
                "target_transform": row["target_transform"],
                "ridge_alpha": row["ridge_alpha"],
                "terms": row["equation_terms"],
                "train_r2_on_16A": row["train_r2_on_16A"],
            }
            for row in model_rows
        },
        "heater_affine_calibration": calibrator_payload,
    }
    (OUTPUT_DIR / "mechanistic_nonlinear_parameter_bundle_v5.json").write_text(
        json.dumps(param_payload, indent=2),
        encoding="utf-8",
    )

    print("Mechanistic nonlinear v5 complete.")
    print(f"Output dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
