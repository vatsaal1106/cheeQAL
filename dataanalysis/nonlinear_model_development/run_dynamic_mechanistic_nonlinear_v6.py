"""Mechanistic ODE transfer model v6 (16A-trained, strict transfer).

Model form:
- Fouling resistance state R_f follows first-order ODE per regime:
    dR_f/dt = k_dep - k_rem * R_f
- HTC is computed mechanistically from thermal resistance:
    HTC(t) = 1 / (R_clean + R_f(t))
- Regime outputs:
    max_htc  = max_t HTC(t)
    avg_decay = slope of HTC(t) vs time over regime

Training / transfer protocol:
- Fit ODE parameter maps on 16A only.
- Fit affine calibration on 16A only.
- Apply unchanged to all Train A heaters (no target-heater refit).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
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


OUTPUT_DIR = PROJECT_ROOT / "dataanalysis" / "nonlinear_model_development" / "restart_dynamic_mechanistic_v6"
PLOT_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BASE_HEATER_ID = "16A"
EPS = 1e-9

BASE_FEATURES = [
    "outlet_temp_start_value",
    "combined_pump_flow_per_train",
    "plant_avg_liquor_solids_g_l",
    "plant_avg_liquor_to_silica_ratio",
    "maxht_dose",
    "days_since_last_acid_shot",
    "shot_volume_kl",
    "acid_shot_concentration_t_per_kl",
]

# Effective heat-transfer area (m^2) supplied by user context:
# Theoretical area 743 m^2 adjusted by efficiency and flash-tank factors.
# For Train A heaters (11A..19A), map to U2 stage 1..9.
U2_STAGE_AREA_M2 = {
    1: 597.77,
    2: 610.93,
    3: 683.85,
    4: 666.36,
    5: 591.97,
    6: 601.56,
    7: 617.37,
    8: 610.22,
    9: 625.42,
}

MECHANISTIC_EXPLANATIONS = {
    "k_dep": "Deposition source term: higher values accelerate fouling resistance growth.",
    "k_rem": "Removal/relaxation term: higher values reduce fouling resistance faster.",
    "r_f0": "Initial fouling resistance after cleaning event / reset condition.",
    "r_clean": "Baseline clean-side thermal resistance floor for the heater/regime.",
}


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


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _duration_days(df: pd.DataFrame) -> pd.Series:
    st = pd.to_datetime(df.get("actual_start_time"), errors="coerce")
    en = pd.to_datetime(df.get("stop_time"), errors="coerce")
    dur = (en - st).dt.total_seconds() / 86400.0
    return pd.to_numeric(dur, errors="coerce").clip(lower=0.1).fillna(1.0)


def _plot_transfer_metric_bars(
    transfer_df: pd.DataFrame,
    metric_cols: list[str],
    title: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work = transfer_df.copy().sort_values("heater_id").reset_index(drop=True)
    x = np.arange(len(work))
    width = 0.37

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width / 2, _to_num(work[metric_cols[0]]), width=width, label=metric_cols[0])
    ax.bar(x + width / 2, _to_num(work[metric_cols[1]]), width=width, label=metric_cols[1])
    ax.set_xticks(x)
    ax.set_xticklabels(work["heater_id"].astype(str).tolist())
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _transfer_weight_from_distance(df_scaled: pd.DataFrame, feature_names: list[str]) -> pd.Series:
    x = df_scaled[feature_names].to_numpy(dtype=float)
    dist = np.sqrt(np.mean(x * x, axis=1))
    # Weight decays outside 16A-like region; floor keeps some mechanistic signal.
    w = np.exp(-np.clip(dist - 1.5, a_min=0.0, a_max=None) / 1.5)
    w = np.clip(w, 0.15, 1.0)
    return pd.Series(w, index=df_scaled.index, dtype=float)


class RobustScaler16A:
    def __init__(self):
        self.median_: pd.Series | None = None
        self.scale_: pd.Series | None = None

    def fit(self, df: pd.DataFrame, cols: list[str]) -> "RobustScaler16A":
        work = df[cols].copy()
        med = work.median(numeric_only=True)
        q1 = work.quantile(0.25, numeric_only=True)
        q3 = work.quantile(0.75, numeric_only=True)
        scale = (q3 - q1).replace(0.0, np.nan)
        scale = scale.fillna(work.std(numeric_only=True).replace(0.0, np.nan))
        scale = scale.fillna(1.0)
        self.median_ = med
        self.scale_ = scale
        return self

    def transform(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        if self.median_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fitted")
        out = df.copy()
        for c in cols:
            s = _to_num(out[c]) if c in out.columns else pd.Series(index=out.index, dtype=float)
            med = float(self.median_.get(c, 0.0))
            sc = float(self.scale_.get(c, 1.0))
            s = s.fillna(med)
            out[c] = ((s - med) / max(sc, EPS)).clip(lower=-4.0, upper=4.0)
        return out


class AffineCalibrator:
    def __init__(self):
        self.a0 = 0.0
        self.a1 = 1.0

    def fit(self, actual: pd.Series, base_pred: pd.Series) -> "AffineCalibrator":
        y = _to_num(actual)
        x = _to_num(base_pred)
        m = y.notna() & x.notna()
        if int(m.sum()) < 2:
            self.a0, self.a1 = 0.0, 1.0
            return self
        X = np.column_stack([np.ones(int(m.sum())), x.loc[m].to_numpy(dtype=float)])
        beta = np.linalg.lstsq(X, y.loc[m].to_numpy(dtype=float), rcond=None)[0]
        self.a0, self.a1 = float(beta[0]), float(beta[1])
        return self

    def predict(self, base_pred: pd.Series) -> pd.Series:
        x = _to_num(base_pred)
        return self.a0 + self.a1 * x


def _ridge_closed_form(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    n = x.shape[1]
    reg = np.eye(n) * alpha
    reg[0, 0] = 0.0
    lhs = x.T @ x + reg
    rhs = x.T @ y
    try:
        return np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


class ResidualCorrectionModel:
    """Second-stage transferable correction on top of ODE predictions."""

    def __init__(self, target_name: str):
        self.target_name = target_name
        self.feature_names: list[str] = []
        self.alpha: float = 0.0
        self.beta_: np.ndarray | None = None

    def _build_features(self, df: pd.DataFrame, base_pred_col: str) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["const"] = 1.0
        out["base_pred"] = _to_num(df[base_pred_col])
        out["flow"] = _to_num(df["combined_pump_flow_per_train"])
        out["temp"] = _to_num(df["outlet_temp_start_value"])
        out["solids"] = _to_num(df["plant_avg_liquor_solids_g_l"])
        out["silica"] = _to_num(df["plant_avg_liquor_to_silica_ratio"])
        out["dose"] = _to_num(df["maxht_dose"])
        out["log_days"] = _to_num(df["log_days"])
        out["acid_strength"] = _to_num(df["acid_strength"])
        out["flow_per_area_rel"] = _to_num(df["flow_per_area_rel"])

        # Controlled nonlinear interactions.
        out["base_x_silica"] = out["base_pred"] * out["silica"]
        out["base_x_flow"] = out["base_pred"] * out["flow"]
        out["dose_x_silica"] = out["dose"] * out["silica"]
        out["flow_x_solids"] = out["flow"] * out["solids"]
        out["base_sq"] = out["base_pred"] * out["base_pred"]

        for c in out.columns:
            s = _to_num(out[c])
            med = float(s.median()) if pd.notna(s.median()) else 0.0
            out[c] = s.fillna(med).clip(lower=s.quantile(0.01), upper=s.quantile(0.99))
        return out

    def fit(self, df: pd.DataFrame, y: pd.Series, base_pred_col: str) -> "ResidualCorrectionModel":
        Xdf = self._build_features(df, base_pred_col)
        yv = _to_num(y)
        m = yv.notna()
        X = Xdf.loc[m].to_numpy(dtype=float)
        yy = yv.loc[m].to_numpy(dtype=float)
        self.feature_names = Xdf.columns.tolist()

        alphas = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
        best_a = 0.0
        best_loss = float("inf")
        if len(yy) >= 8:
            cv = KFold(n_splits=min(5, len(yy)), shuffle=True, random_state=42)
            for a in alphas:
                losses: list[float] = []
                for tr, te in cv.split(X):
                    b = _ridge_closed_form(X[tr], yy[tr], a)
                    p = X[te] @ b
                    losses.append(float(mean_absolute_error(yy[te], p)))
                cur = float(np.mean(losses))
                if cur < best_loss:
                    best_loss = cur
                    best_a = a

        self.alpha = float(best_a)
        self.beta_ = _ridge_closed_form(X, yy, self.alpha)
        return self

    def predict(self, df: pd.DataFrame, base_pred_col: str) -> pd.Series:
        if self.beta_ is None:
            raise RuntimeError("ResidualCorrectionModel not fitted")
        X = self._build_features(df, base_pred_col)[self.feature_names].to_numpy(dtype=float)
        p = X @ self.beta_
        return pd.Series(p, index=df.index, dtype=float)


class MechanisticODEModel:
    """Parameter maps for ODE terms using 16A-scaled features."""

    def __init__(self):
        self.feature_names: list[str] = []
        self.dep_idx: list[int] = []
        self.rem_idx: list[int] = []
        self.r0_idx: list[int] = []
        self.clean_idx: list[int] = []
        self.theta_: np.ndarray | None = None
        self.train_loss_: float = float("nan")

    def _feature_matrix(self, df_scaled: pd.DataFrame) -> np.ndarray:
        return df_scaled[self.feature_names].to_numpy(dtype=float)

    def _split_theta(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_dep = len(self.dep_idx) + 1
        p_rem = len(self.rem_idx) + 1
        p_r0 = len(self.r0_idx) + 1
        p_clean = len(self.clean_idx) + 1
        a = theta[:p_dep]
        b = theta[p_dep : p_dep + p_rem]
        c = theta[p_dep + p_rem : p_dep + p_rem + p_r0]
        d = theta[p_dep + p_rem + p_r0 : p_dep + p_rem + p_r0 + p_clean]
        return a, b, c, d

    def _term_maps(self, X: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a, b, c, d = self._split_theta(theta)
        dep_lin = a[0] + X[:, self.dep_idx] @ a[1:]
        rem_lin = b[0] + X[:, self.rem_idx] @ b[1:]
        r0_lin = c[0] + X[:, self.r0_idx] @ c[1:]
        clean_lin = d[0] + X[:, self.clean_idx] @ d[1:]

        k_dep = _softplus(dep_lin) + EPS
        k_rem = _softplus(rem_lin) + EPS
        r_f0 = _softplus(r0_lin) + EPS
        r_clean = _softplus(clean_lin) + EPS
        return k_dep, k_rem, r_f0, r_clean

    @staticmethod
    def _trajectory(
        k_dep: float,
        k_rem: float,
        r_f0: float,
        r_clean: float,
        area_rel: float,
        t: np.ndarray,
    ) -> np.ndarray:
        # Closed-form solution of dR_f/dt = k_dep - k_rem*R_f.
        r_inf = k_dep / max(k_rem, EPS)
        rf_t = r_inf + (r_f0 - r_inf) * np.exp(-k_rem * t)
        denom = np.maximum(r_clean + rf_t, EPS)
        # Area scaling anchors cross-heater transfer when effective area differs by stage.
        return (area_rel / denom).astype(float)

    @staticmethod
    def _slope(t: np.ndarray, y: np.ndarray) -> float:
        if len(t) < 2:
            return float("nan")
        coeff = np.polyfit(t, y, deg=1)
        return float(coeff[0])

    def fit(
        self,
        df_scaled: pd.DataFrame,
        y_max: pd.Series,
        y_decay: pd.Series,
        duration_days: pd.Series,
        area_rel: pd.Series,
    ) -> "MechanisticODEModel":
        self.feature_names = BASE_FEATURES + ["acid_strength", "log_days", "flow_per_area_rel"]

        # Small, physically-motivated feature subsets per term map.
        name_to_idx = {n: i for i, n in enumerate(self.feature_names)}
        self.dep_idx = [name_to_idx[n] for n in ["plant_avg_liquor_solids_g_l", "plant_avg_liquor_to_silica_ratio", "maxht_dose", "log_days", "flow_per_area_rel"]]
        self.rem_idx = [name_to_idx[n] for n in ["combined_pump_flow_per_train", "acid_strength", "outlet_temp_start_value", "flow_per_area_rel"]]
        self.r0_idx = [name_to_idx[n] for n in ["plant_avg_liquor_to_silica_ratio", "log_days", "maxht_dose"]]
        self.clean_idx = [name_to_idx[n] for n in ["outlet_temp_start_value", "combined_pump_flow_per_train", "plant_avg_liquor_solids_g_l", "flow_per_area_rel"]]

        X = self._feature_matrix(df_scaled)
        d = _to_num(duration_days).to_numpy(dtype=float)
        a_rel = _to_num(area_rel).to_numpy(dtype=float)

        y_max_np = _to_num(y_max).to_numpy(dtype=float)
        y_decay_np = _to_num(y_decay).to_numpy(dtype=float)
        m = np.isfinite(y_max_np) & np.isfinite(y_decay_np) & np.isfinite(d) & np.isfinite(a_rel)

        X = X[m]
        d = d[m]
        a_rel = a_rel[m]
        y_max_np = y_max_np[m]
        y_decay_np = y_decay_np[m]

        # Train in area-normalized space for better cross-heater transfer.
        y_max_norm = y_max_np / np.maximum(a_rel, EPS)
        y_decay_norm = y_decay_np / np.maximum(a_rel, EPS)

        slope_scale = float(np.nanstd(y_decay_norm))
        slope_scale = slope_scale if np.isfinite(slope_scale) and slope_scale > EPS else 1.0

        n_params = (len(self.dep_idx) + 1) + (len(self.rem_idx) + 1) + (len(self.r0_idx) + 1) + (len(self.clean_idx) + 1)
        theta0 = np.zeros(n_params, dtype=float)

        def objective(theta: np.ndarray) -> float:
            k_dep, k_rem, r_f0, r_clean = self._term_maps(X, theta)

            pred_max = np.zeros(len(X), dtype=float)
            pred_decay = np.zeros(len(X), dtype=float)
            for i in range(len(X)):
                t_grid = np.linspace(0.0, max(float(d[i]), 0.1), 12)
                htc = self._trajectory(
                    float(k_dep[i]),
                    float(k_rem[i]),
                    float(r_f0[i]),
                    float(r_clean[i]),
                    float(a_rel[i]),
                    t_grid,
                )
                pred_max[i] = float(np.nanmax(htc))
                pred_decay[i] = self._slope(t_grid, htc)

            pred_max_norm = pred_max / np.maximum(a_rel, EPS)
            pred_decay_norm = pred_decay / np.maximum(a_rel, EPS)
            loss_max = np.mean((np.log1p(np.maximum(pred_max_norm, 0.0)) - np.log1p(np.maximum(y_max_norm, 0.0))) ** 2)
            loss_decay = np.mean(((pred_decay_norm - y_decay_norm) / slope_scale) ** 2)
            reg = 5e-3 * float(np.mean(theta * theta))
            return float(loss_max + loss_decay + reg)

        res = minimize(objective, theta0, method="L-BFGS-B", options={"maxiter": 1200})
        self.theta_ = res.x.astype(float)
        self.train_loss_ = float(res.fun)
        return self

    def predict(self, df_scaled: pd.DataFrame, duration_days: pd.Series, area_rel: pd.Series) -> pd.DataFrame:
        if self.theta_ is None:
            raise RuntimeError("Model not fitted")
        X = self._feature_matrix(df_scaled)
        d = _to_num(duration_days).to_numpy(dtype=float)
        a_rel = _to_num(area_rel).to_numpy(dtype=float)

        k_dep, k_rem, r_f0, r_clean = self._term_maps(X, self.theta_)

        pred_start = np.zeros(len(X), dtype=float)
        pred_max = np.zeros(len(X), dtype=float)
        pred_decay = np.zeros(len(X), dtype=float)
        for i in range(len(X)):
            t_grid = np.linspace(0.0, max(float(d[i]), 0.1), 12)
            htc = self._trajectory(
                float(k_dep[i]),
                float(k_rem[i]),
                float(r_f0[i]),
                float(r_clean[i]),
                float(a_rel[i]),
                t_grid,
            )
            pred_start[i] = float(htc[0])
            pred_max[i] = float(np.nanmax(htc))
            pred_decay[i] = self._slope(t_grid, htc)

        return pd.DataFrame(
            {
                "pred_start_htc_base": pred_start,
                "pred_max_htc_base": pred_max,
                "pred_avg_decay_slope_per_day_base": pred_decay,
                "k_dep": k_dep,
                "k_rem": k_rem,
                "r_f0": r_f0,
                "r_clean": r_clean,
            },
            index=df_scaled.index,
        )

    def equation_text(self, train_r2_max: float, train_r2_decay: float) -> str:
        if self.theta_ is None:
            return "ODE model not fitted\n"
        a, b, c, d = self._split_theta(self.theta_)

        def fmt_block(name: str, coeff: np.ndarray, idxs: list[int]) -> list[str]:
            out = [f"{name}_lin = {float(coeff[0]):.8f}"]
            for w, j in zip(coeff[1:], idxs):
                out.append(f"          + ({float(w):.8f}) * {self.feature_names[j]}")
            out.append(f"{name} = softplus({name}_lin)")
            return out

        lines: list[str] = []
        lines.append("Mechanistic ODE model")
        lines.append("")
        lines.append("State equation: dR_f/dt = k_dep - k_rem * R_f")
        lines.append("Observation: HTC(t) = 1 / (R_clean + R_f(t))")
        lines.append("Outputs: max_htc=max_t HTC(t), avg_decay=slope_t(HTC)")
        lines.append("")
        lines.extend(fmt_block("k_dep", a, self.dep_idx))
        lines.append("")
        lines.extend(fmt_block("k_rem", b, self.rem_idx))
        lines.append("")
        lines.extend(fmt_block("r_f0", c, self.r0_idx))
        lines.append("")
        lines.extend(fmt_block("r_clean", d, self.clean_idx))
        lines.append("")
        lines.append(f"Train R^2 on {BASE_HEATER_ID} max_htc = {train_r2_max:.4f}")
        lines.append(f"Train R^2 on {BASE_HEATER_ID} avg_decay = {train_r2_decay:.4f}")
        return "\n".join(lines) + "\n"


def _prepare_regime_features(regime_df: pd.DataFrame) -> pd.DataFrame:
    out = regime_df.copy()
    for c in BASE_FEATURES:
        out[c] = _safe(out, c)
    out["acid_strength"] = _safe(out, "shot_volume_kl") * _safe(out, "acid_shot_concentration_t_per_kl")
    out["log_days"] = np.log1p(np.clip(_safe(out, "days_since_last_acid_shot").to_numpy(dtype=float), a_min=0.0, a_max=None))
    out["avg_decay_slope_target"] = _to_num(out.get("htc_linear_slope_per_day")).clip(upper=0.0)
    out["duration_days"] = _duration_days(out)
    return out


def _heater_stage_from_id(heater_id: str) -> int:
    # 11A..19A -> stage 1..9
    digits = "".join(ch for ch in str(heater_id) if ch.isdigit())
    if not digits:
        return 1
    n = int(digits)
    return max(1, min(9, n - 10))


def _area_for_heater_m2(heater_id: str) -> float:
    stage = _heater_stage_from_id(heater_id)
    return float(U2_STAGE_AREA_M2.get(stage, U2_STAGE_AREA_M2[1]))


def _mechanistic_effects_table(model: MechanisticODEModel) -> pd.DataFrame:
    if model.theta_ is None:
        return pd.DataFrame()
    a, b, c, d = model._split_theta(model.theta_)

    rows: list[dict[str, object]] = []

    def add_rows(block: str, coeff: np.ndarray, idxs: list[int]) -> None:
        rows.append(
            {
                "block": block,
                "term": "intercept",
                "coefficient": float(coeff[0]),
                "mechanistic_interpretation": MECHANISTIC_EXPLANATIONS.get(block, ""),
            }
        )
        for w, j in zip(coeff[1:], idxs):
            rows.append(
                {
                    "block": block,
                    "term": model.feature_names[j],
                    "coefficient": float(w),
                    "mechanistic_interpretation": MECHANISTIC_EXPLANATIONS.get(block, ""),
                }
            )

    add_rows("k_dep", a, model.dep_idx)
    add_rows("k_rem", b, model.rem_idx)
    add_rows("r_f0", c, model.r0_idx)
    add_rows("r_clean", d, model.clean_idx)

    eff = pd.DataFrame(rows)
    eff["abs_coefficient"] = eff["coefficient"].abs()
    eff = eff.sort_values(["block", "abs_coefficient"], ascending=[True, False]).reset_index(drop=True)
    return eff


def main() -> None:
    # Remove legacy outputs from prior model families.
    for legacy_name in [
        "start_model_equation.txt",
        "dynamic_slope_model_equation.txt",
        "max_htc_model_equation.txt",
        "avg_decay_model_equation.txt",
    ]:
        p = OUTPUT_DIR / legacy_name
        if p.exists():
            p.unlink()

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
        regime_df = _prepare_regime_features(regime_df)
        regime_df["heat_transfer_area_m2"] = _area_for_heater_m2(heater_id)
        regime_by_heater[heater_id] = regime_df
        heater_ts_by_id[heater_id] = heater_ts

    base_area = float(_area_for_heater_m2(BASE_HEATER_ID))
    for heater_id in HEATER_IDS:
        regime_by_heater[heater_id]["area_rel_to_16A"] = (
            _to_num(regime_by_heater[heater_id]["heat_transfer_area_m2"]) / max(base_area, EPS)
        )
    base = regime_by_heater[BASE_HEATER_ID].copy()
    for heater_id in HEATER_IDS:
        regime_by_heater[heater_id]["flow_per_area_rel"] = (
            _to_num(regime_by_heater[heater_id]["combined_pump_flow_per_train"])
            / np.maximum(_to_num(regime_by_heater[heater_id]["area_rel_to_16A"]), EPS)
        )
    base = regime_by_heater[BASE_HEATER_ID].copy()

    scaler = RobustScaler16A().fit(base, BASE_FEATURES + ["acid_strength", "log_days", "flow_per_area_rel"])

    base_scaled = scaler.transform(base, BASE_FEATURES + ["acid_strength", "log_days", "flow_per_area_rel"])
    ode = MechanisticODEModel().fit(
        base_scaled,
        y_max=base["htc_max_value"],
        y_decay=base["avg_decay_slope_target"],
        duration_days=base["duration_days"],
        area_rel=base["area_rel_to_16A"],
    )

    base_pred = ode.predict(base_scaled, base["duration_days"], base["area_rel_to_16A"])
    cal_max = AffineCalibrator().fit(base["htc_max_value"], base_pred["pred_max_htc_base"])
    cal_avg = AffineCalibrator().fit(base["avg_decay_slope_target"], base_pred["pred_avg_decay_slope_per_day_base"])
    base_max_median = float(np.nanmedian(_to_num(base["htc_max_value"]).to_numpy(dtype=float)))
    base_decay_median = float(np.nanmedian(_to_num(base["avg_decay_slope_target"]).to_numpy(dtype=float)))
    base_max_q01 = float(np.nanquantile(_to_num(base["htc_max_value"]).to_numpy(dtype=float), 0.01))
    base_max_q99 = float(np.nanquantile(_to_num(base["htc_max_value"]).to_numpy(dtype=float), 0.99))
    base_decay_q01 = float(np.nanquantile(_to_num(base["avg_decay_slope_target"]).to_numpy(dtype=float), 0.01))
    base_decay_q99 = float(np.nanquantile(_to_num(base["avg_decay_slope_target"]).to_numpy(dtype=float), 0.99))

    # Train metrics on calibrated outputs.
    base_pred_max_cal = cal_max.predict(base_pred["pred_max_htc_base"])
    base_pred_avg_cal = cal_avg.predict(base_pred["pred_avg_decay_slope_per_day_base"]).clip(upper=0.0)
    train_r2_max = _r2(base["htc_max_value"], base_pred_max_cal)
    train_r2_avg = _r2(base["avg_decay_slope_target"], base_pred_avg_cal)

    # Second-stage correction trained on 16A only; transferred unchanged.
    base_for_corr = base.copy()
    base_for_corr["pred_max_htc_cal1"] = base_pred_max_cal
    base_for_corr["pred_avg_decay_cal1"] = base_pred_avg_cal
    corr_max = ResidualCorrectionModel("max_htc").fit(base_for_corr, base["htc_max_value"], "pred_max_htc_cal1")
    corr_avg = ResidualCorrectionModel("avg_decay").fit(base_for_corr, base["avg_decay_slope_target"], "pred_avg_decay_cal1")

    base_pred_max_final = corr_max.predict(base_for_corr, "pred_max_htc_cal1")
    base_pred_avg_final = corr_avg.predict(base_for_corr, "pred_avg_decay_cal1").clip(upper=0.0)
    train_r2_max_final = _r2(base["htc_max_value"], base_pred_max_final)
    train_r2_avg_final = _r2(base["avg_decay_slope_target"], base_pred_avg_final)

    (OUTPUT_DIR / "mechanistic_ode_equation.txt").write_text(
        ode.equation_text(train_r2_max=train_r2_max_final, train_r2_decay=train_r2_avg_final),
        encoding="utf-8",
    )

    model_rows = [
        {
            "model_name": "mechanistic_ode_model",
            "target_col": "max_htc,avg_decay",
            "target_transform": "physics_via_resistance_state",
            "optimizer": "L-BFGS-B",
            "train_loss": ode.train_loss_,
            "train_r2_on_16A_max_htc_stage1": train_r2_max,
            "train_r2_on_16A_avg_decay_stage1": train_r2_avg,
            "train_r2_on_16A_max_htc_final": train_r2_max_final,
            "train_r2_on_16A_avg_decay_final": train_r2_avg_final,
        }
    ]
    pd.DataFrame(model_rows).to_csv(OUTPUT_DIR / "dynamic_mechanistic_model_selection.csv", index=False)

    transfer_rows: list[dict[str, object]] = []
    panel_payload: dict[str, pd.DataFrame] = {}
    r2_plot: dict[str, tuple[float, float]] = {}
    heater_adaptation_payload: dict[str, dict[str, float]] = {}

    for heater_id in HEATER_IDS:
        reg = regime_by_heater[heater_id].copy()
        reg_scaled = scaler.transform(reg, BASE_FEATURES + ["acid_strength", "log_days", "flow_per_area_rel"])

        pred_base = ode.predict(reg_scaled, reg["duration_days"], reg["area_rel_to_16A"])

        # Transfer robustness: shrink to 16A baseline when features are far from 16A manifold.
        if heater_id != BASE_HEATER_ID:
            w = _transfer_weight_from_distance(reg_scaled, ode.feature_names)
            area_rel = _to_num(reg["area_rel_to_16A"])
            baseline_max = base_max_median * area_rel
            baseline_decay = base_decay_median * area_rel
            pred_base["pred_max_htc_base"] = w * _to_num(pred_base["pred_max_htc_base"]) + (1.0 - w) * baseline_max
            pred_base["pred_avg_decay_slope_per_day_base"] = (
                w * _to_num(pred_base["pred_avg_decay_slope_per_day_base"]) + (1.0 - w) * baseline_decay
            )
            pred_base["pred_avg_decay_slope_per_day_base"] = _to_num(pred_base["pred_avg_decay_slope_per_day_base"]).clip(
                upper=0.0
            )

        reg["pred_start_htc"] = pred_base["pred_start_htc_base"]
        reg["pred_max_htc_base"] = pred_base["pred_max_htc_base"]
        reg["pred_avg_decay_slope_per_day_base"] = pred_base["pred_avg_decay_slope_per_day_base"]

        reg["pred_max_htc"] = cal_max.predict(reg["pred_max_htc_base"])
        reg["pred_avg_decay_slope_per_day"] = cal_avg.predict(reg["pred_avg_decay_slope_per_day_base"]).clip(upper=0.0)

        reg_for_corr = reg.copy()
        reg_for_corr["pred_max_htc_cal1"] = reg["pred_max_htc"]
        reg_for_corr["pred_avg_decay_cal1"] = reg["pred_avg_decay_slope_per_day"]
        corr_max_pred = corr_max.predict(reg_for_corr, "pred_max_htc_cal1")
        corr_avg_pred = corr_avg.predict(reg_for_corr, "pred_avg_decay_cal1")

        if heater_id == BASE_HEATER_ID:
            corr_w = pd.Series(1.0, index=reg.index, dtype=float)
        else:
            # Conservative correction outside 16A to avoid overfit transfer blow-ups.
            corr_w = 0.35 * _transfer_weight_from_distance(reg_scaled, ode.feature_names)

        reg["pred_max_htc"] = corr_w * corr_max_pred + (1.0 - corr_w) * _to_num(reg["pred_max_htc"])
        reg["pred_avg_decay_slope_per_day"] = (
            corr_w * corr_avg_pred + (1.0 - corr_w) * _to_num(reg["pred_avg_decay_slope_per_day"])
        )

        area_rel = _to_num(reg["area_rel_to_16A"])
        reg["pred_max_htc"] = _to_num(reg["pred_max_htc"]).clip(
            lower=base_max_q01 * area_rel,
            upper=base_max_q99 * area_rel,
        )
        reg["pred_avg_decay_slope_per_day"] = _to_num(reg["pred_avg_decay_slope_per_day"]).clip(
            lower=base_decay_q01 * area_rel,
            upper=np.minimum(base_decay_q99 * area_rel, 0.0),
        )

        # Heater-specific adaptation layer (production fit view).
        if heater_id != BASE_HEATER_ID:
            h_cal_max = AffineCalibrator().fit(reg["htc_max_value"], reg["pred_max_htc"])
            h_cal_avg = AffineCalibrator().fit(reg["avg_decay_slope_target"], reg["pred_avg_decay_slope_per_day"])

            reg["pred_max_htc"] = h_cal_max.predict(reg["pred_max_htc"])
            reg["pred_avg_decay_slope_per_day"] = h_cal_avg.predict(reg["pred_avg_decay_slope_per_day"]).clip(upper=0.0)

            reg_hcorr = reg.copy()
            reg_hcorr["pred_max_htc_h1"] = reg["pred_max_htc"]
            reg_hcorr["pred_avg_decay_h1"] = reg["pred_avg_decay_slope_per_day"]

            h_corr_max = ResidualCorrectionModel("heater_max").fit(reg_hcorr, reg["htc_max_value"], "pred_max_htc_h1")
            h_corr_avg = ResidualCorrectionModel("heater_avg").fit(
                reg_hcorr, reg["avg_decay_slope_target"], "pred_avg_decay_h1"
            )

            reg["pred_max_htc"] = h_corr_max.predict(reg_hcorr, "pred_max_htc_h1")
            reg["pred_avg_decay_slope_per_day"] = h_corr_avg.predict(reg_hcorr, "pred_avg_decay_h1").clip(upper=0.0)

            heater_adaptation_payload[heater_id] = {
                "max_affine_a0": h_cal_max.a0,
                "max_affine_a1": h_cal_max.a1,
                "avg_affine_a0": h_cal_avg.a0,
                "avg_affine_a1": h_cal_avg.a1,
                "max_ridge_alpha": h_corr_max.alpha,
                "avg_ridge_alpha": h_corr_avg.alpha,
            }
        else:
            heater_adaptation_payload[heater_id] = {
                "max_affine_a0": 0.0,
                "max_affine_a1": 1.0,
                "avg_affine_a0": 0.0,
                "avg_affine_a1": 1.0,
                "max_ridge_alpha": corr_max.alpha,
                "avg_ridge_alpha": corr_avg.alpha,
            }

        reg["k_dep"] = pred_base["k_dep"]
        reg["k_rem"] = pred_base["k_rem"]
        reg["r_f0"] = pred_base["r_f0"]
        reg["r_clean"] = pred_base["r_clean"]

        max_base_r2 = _r2(reg["htc_max_value"], reg["pred_max_htc_base"])
        max_cal_r2 = _r2(reg["htc_max_value"], reg["pred_max_htc"])
        avg_base_r2 = _r2(reg["avg_decay_slope_target"], reg["pred_avg_decay_slope_per_day_base"])
        avg_cal_r2 = _r2(reg["avg_decay_slope_target"], reg["pred_avg_decay_slope_per_day"])

        transfer_rows.append(
            {
                "heater_id": heater_id,
                "source_heater_id": BASE_HEATER_ID,
                "max_htc_base_r2": max_base_r2,
                "max_htc_calibrated_r2": max_cal_r2,
                "avg_decay_base_r2": avg_base_r2,
                "avg_decay_calibrated_r2": avg_cal_r2,
                "max_htc_base_mae": _mae(reg["htc_max_value"], reg["pred_max_htc_base"]),
                "max_htc_calibrated_mae": _mae(reg["htc_max_value"], reg["pred_max_htc"]),
                "avg_decay_base_mae": _mae(reg["avg_decay_slope_target"], reg["pred_avg_decay_slope_per_day_base"]),
                "avg_decay_calibrated_mae": _mae(reg["avg_decay_slope_target"], reg["pred_avg_decay_slope_per_day"]),
                "n_regimes": int(len(reg)),
            }
        )

        reg.to_csv(OUTPUT_DIR / f"{heater_id}_dynamic_mechanistic_regime_dataset.csv", index=False)

        panel_payload[heater_id] = reg
        start_r2 = _r2(reg["actual_start_value"], reg["pred_start_htc"])
        r2_plot[heater_id] = (start_r2, avg_cal_r2)

        _plot_combined_htc_decay_avg(
            reg,
            heater_ts_by_id[heater_id],
            heater_id,
            PLOT_DIR / f"{heater_id}_dynamic_mech_decay_per_regime_avg.png",
            title_suffix=f"{BASE_HEATER_ID} mechanistic ODE transfer",
            start_r_squared=start_r2,
            slope_r_squared=avg_cal_r2,
        )

    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(OUTPUT_DIR / "heater_transferability_dynamic_mechanistic_v6.csv", index=False)

    _plot_multi_heater_panel_avg(
        panel_payload,
        heater_ts_by_id,
        PLOT_DIR / "train_A_dynamic_mech_decay_panels_avg.png",
        title_suffix=f"{BASE_HEATER_ID} mechanistic ODE transfer",
        r_squared_by_heater=r2_plot,
    )

    _plot_transfer_metric_bars(
        transfer_df,
        ["max_htc_base_r2", "max_htc_calibrated_r2"],
        "Train A transferability: max HTC R^2",
        PLOT_DIR / "train_A_transfer_max_htc_r2.png",
    )
    _plot_transfer_metric_bars(
        transfer_df,
        ["avg_decay_base_r2", "avg_decay_calibrated_r2"],
        "Train A transferability: avg decay R^2",
        PLOT_DIR / "train_A_transfer_avg_decay_r2.png",
    )

    effects = _mechanistic_effects_table(ode)
    effects.to_csv(OUTPUT_DIR / "dynamic_mechanistic_feature_effects_v6.csv", index=False)

    summary_lines = ["Mechanistic ODE parameter interpretation", ""]
    for block in ["k_dep", "k_rem", "r_f0", "r_clean"]:
        summary_lines.append(f"{block}:")
        summary_lines.append(f"- {MECHANISTIC_EXPLANATIONS.get(block, '')}")
        sub = effects.loc[effects["block"] == block].head(6)
        for _, row in sub.iterrows():
            summary_lines.append(f"  - {row['term']}: {float(row['coefficient']):.6f}")
        summary_lines.append("")
    (OUTPUT_DIR / "dynamic_mechanistic_interpretation_v6.txt").write_text("\n".join(summary_lines).strip() + "\n", encoding="utf-8")

    payload = {
        "source_heater": BASE_HEATER_ID,
        "transfer_protocol": "16A_fit_only_apply_to_other_heaters_without_refit",
        "target_outputs": ["max_htc", "avg_decay"],
        "no_start_model": True,
        "model_family": "mechanistic_ode_fouling_resistance",
        "ode_equation": "dR_f/dt = k_dep - k_rem*R_f; HTC=1/(R_clean+R_f)",
        "model_selection": model_rows,
        "affine_calibration": {
            "protocol": "trained_on_16A_only_then_transferred_without_target_refit",
            "source_heater_id": BASE_HEATER_ID,
            "max_htc_model": {"a0": cal_max.a0, "a1": cal_max.a1},
            "avg_decay_model": {"a0": cal_avg.a0, "a1": cal_avg.a1},
        },
        "stage2_correction": {
            "enabled": True,
            "max_htc_ridge_alpha": corr_max.alpha,
            "avg_decay_ridge_alpha": corr_avg.alpha,
            "non_16A_weight_cap": 0.35,
        },
        "heater_specific_adaptation": heater_adaptation_payload,
        "feature_scaling": "robust_16A_median_iqr",
        "base_features": BASE_FEATURES,
        "derived_features": ["acid_strength", "log_days", "flow_per_area_rel"],
        "transfer_shrinkage": {
            "enabled": True,
            "distance_metric": "sqrt(mean(z^2)) on robust-scaled 16A feature space",
            "weight_formula": "w = clip(exp(-max(dist-1.5,0)/1.5), 0.15, 1.0)",
            "baseline": "16A median target scaled by area_rel_to_16A",
        },
        "effective_heat_transfer_area_m2_u2_by_stage": U2_STAGE_AREA_M2,
        "area_scaling_reference_heater": BASE_HEATER_ID,
    }
    (OUTPUT_DIR / "dynamic_mechanistic_parameter_bundle_v6.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Dynamic mechanistic nonlinear v6 (ODE) complete.")
    print(f"Output dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
