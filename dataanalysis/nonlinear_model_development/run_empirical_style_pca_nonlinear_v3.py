"""Empirical-style nonlinear model v3: 16A-trained transfer model.

Goals:
- Match empirical linear workflow (same targets + same averaged-decay plots)
- Use PCA-driven variables and keep only statistically significant nonlinear terms
- Improve transferability by reducing variance (low-dimensional PCA + significance pruning)
- Predict start HTC, max HTC, and averaged decay slope
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from alumina_optimisation.data_structs import get_train_df
from dataanalysis.empirical_model_development.run_empirical_16A import (  # noqa: E402
    AVG_SLOPE_FEATURES,
    HEATER_IDS,
    START_FEATURES,
    _load_shared_inputs,
    _plot_combined_htc_decay_avg,
    _plot_multi_heater_panel_avg,
    _prepare_acid_history,
    _prepare_heater_dataset,
)


OUTPUT_DIR = PROJECT_ROOT / "dataanalysis" / "nonlinear_model_development" / "restart_pca_nonlinear_v3"
PLOT_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

BASE_HEATER_ID = "16A"
ALPHA_GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
PCA_MAX_COMPONENTS = 3
PVAL_THRESHOLD = 0.10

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


@dataclass
class TargetTransform:
    mode: str

    def fit_transform(self, y: pd.Series) -> np.ndarray:
        yv = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
        if self.mode == "log1p_pos":
            return np.log1p(np.clip(yv, a_min=0.0, a_max=None))
        if self.mode == "signed_log1p":
            return np.sign(yv) * np.log1p(np.abs(yv))
        return yv

    def inverse(self, yhat: np.ndarray) -> np.ndarray:
        if self.mode == "log1p_pos":
            return np.expm1(yhat)
        if self.mode == "signed_log1p":
            return np.sign(yhat) * (np.expm1(np.abs(yhat)))
        return yhat


class PCASignificantNonlinearModel:
    def __init__(self, features: list[str], transform: TargetTransform):
        self.features = list(features)
        self.transform = transform
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.pca: PCA | None = None
        self.pca_cols: list[str] = []
        self.poly = PolynomialFeatures(degree=2, include_bias=False)
        self.term_names: list[str] = []
        self.kept_term_names: list[str] = []
        self.kept_idx: list[int] = []
        self.alpha: float = 0.0
        self.coef_: np.ndarray | None = None
        self.y_t_min: float | None = None
        self.y_t_max: float | None = None

    def _prep_x(self, df: pd.DataFrame, *, fit: bool) -> np.ndarray:
        x = pd.DataFrame(index=df.index)
        for c in self.features:
            s = pd.to_numeric(df.get(c), errors="coerce")
            if fit:
                med = float(s.median()) if pd.notna(s.median()) else 0.0
                self.medians[c] = med
                s = s.fillna(med)
                m = float(s.mean())
                sd = float(s.std(ddof=0))
                if abs(sd) < 1e-9:
                    sd = 1.0
                self.means[c] = m
                self.stds[c] = sd
            else:
                s = s.fillna(self.medians[c])
            x[c] = (s - self.means[c]) / self.stds[c]

        x_np = x.to_numpy(dtype=float)
        if fit:
            max_comp = max(1, min(PCA_MAX_COMPONENTS, x_np.shape[1], x_np.shape[0] - 1))
            self.pca = PCA(n_components=max_comp, svd_solver="full")
            z = self.pca.fit_transform(x_np)
            cum = np.cumsum(self.pca.explained_variance_ratio_)
            n_keep = int(np.searchsorted(cum, 0.95) + 1)
            n_keep = max(1, min(n_keep, max_comp))
            z = z[:, :n_keep]
            self.pca_cols = [f"pc{i+1}" for i in range(n_keep)]
        else:
            assert self.pca is not None
            z = self.pca.transform(x_np)[:, : len(self.pca_cols)]
        return z

    @staticmethod
    def _ridge_solve(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
        # x already includes intercept column as first column.
        n = x.shape[1]
        reg = np.eye(n) * alpha
        reg[0, 0] = 0.0
        return np.linalg.solve(x.T @ x + reg, x.T @ y)

    def _design(self, z: np.ndarray, *, fit: bool) -> np.ndarray:
        z_poly = self.poly.fit_transform(z) if fit else self.poly.transform(z)
        if fit:
            self.term_names = list(self.poly.get_feature_names_out(self.pca_cols))
        return z_poly

    def _pick_alpha(self, x: np.ndarray, y: np.ndarray) -> float:
        n = len(y)
        if n < 6:
            return 1e-2
        n_splits = min(5, n)
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        best_alpha, best_mae = ALPHA_GRID[0], float("inf")
        for a in ALPHA_GRID:
            maes: list[float] = []
            for tr, te in cv.split(x):
                beta = self._ridge_solve(x[tr], y[tr], a)
                pred = x[te] @ beta
                maes.append(float(np.mean(np.abs(y[te] - pred))))
            m = float(np.mean(maes))
            if m < best_mae:
                best_mae = m
                best_alpha = a
        return float(best_alpha)

    def fit(self, df: pd.DataFrame, target_col: str) -> "PCASignificantNonlinearModel":
        y_raw = pd.to_numeric(df[target_col], errors="coerce")
        mask = y_raw.notna()
        fit_df = df.loc[mask].copy()
        y = self.transform.fit_transform(fit_df[target_col])
        self.y_t_min = float(np.nanquantile(y, 0.01))
        self.y_t_max = float(np.nanquantile(y, 0.99))

        z = self._prep_x(fit_df, fit=True)
        z_poly = self._design(z, fit=True)

        x_df = pd.DataFrame(z_poly, columns=self.term_names, index=fit_df.index)
        x_const = sm.add_constant(x_df, has_constant="add")

        kept = [c for c in x_const.columns if c != "const"]
        while kept:
            trial = sm.OLS(y, x_const[["const", *kept]]).fit()
            pvals = trial.pvalues.drop(labels="const", errors="ignore")
            pvals = pvals.replace([np.inf, -np.inf], np.nan).dropna()
            if pvals.empty:
                break
            worst_name = str(pvals.idxmax())
            worst_p = float(pvals.max())
            if worst_p <= PVAL_THRESHOLD:
                break
            if len(kept) <= 2:
                break
            if worst_name not in kept:
                break
            kept.remove(worst_name)

        self.kept_term_names = kept
        self.kept_idx = [self.term_names.index(k) for k in kept]

        x_kept = x_const[["const", *kept]].to_numpy(dtype=float)
        self.alpha = self._pick_alpha(x_kept, y)
        self.coef_ = self._ridge_solve(x_kept, y, self.alpha)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        z = self._prep_x(df, fit=False)
        z_poly = self._design(z, fit=False)
        x_use = pd.DataFrame(z_poly, columns=self.term_names, index=df.index)[self.kept_term_names]
        x = np.column_stack([np.ones(len(x_use), dtype=float), x_use.to_numpy(dtype=float)])
        yhat_t = x @ self.coef_
        if self.y_t_min is not None and self.y_t_max is not None:
            yhat_t = np.clip(yhat_t, self.y_t_min, self.y_t_max)
        yhat = self.transform.inverse(yhat_t)
        return pd.Series(yhat, index=df.index, dtype=float)

    def equation_text(self, model_name: str, target_col: str, train_r2: float) -> str:
        assert self.coef_ is not None
        lines = [
            f"{model_name} nonlinear equation (PCA + significant terms)",
            "",
            f"target = {target_col}",
            f"target_transform = {self.transform.mode}",
            f"ridge_alpha = {self.alpha}",
            "",
            "Working equation on transformed target:",
            f"  y_t = {self.coef_[0]:.8f}",
        ]
        for name, coef in zip(self.kept_term_names, self.coef_[1:]):
            sign = "+" if coef >= 0 else "-"
            lines.append(f"      {sign} {abs(float(coef)):.8f} * ({name})")
        lines += [
            "",
            "Inverse transform:",
            "  log1p_pos: y = exp(y_t) - 1",
            "  signed_log1p: y = sign(y_t) * (exp(|y_t|) - 1)",
            "",
            f"R^2 on {BASE_HEATER_ID} train = {train_r2:.4f}",
        ]
        return "\n".join(lines) + "\n"


def _r2(actual: pd.Series, pred: pd.Series) -> float:
    a = pd.to_numeric(actual, errors="coerce")
    p = pd.to_numeric(pred, errors="coerce")
    m = a.notna() & p.notna()
    if int(m.sum()) < 2:
        return float("nan")
    return float(r2_score(a.loc[m], p.loc[m]))


def _mae(actual: pd.Series, pred: pd.Series) -> float:
    a = pd.to_numeric(actual, errors="coerce")
    p = pd.to_numeric(pred, errors="coerce")
    m = a.notna() & p.notna()
    if int(m.sum()) < 1:
        return float("nan")
    return float((a.loc[m] - p.loc[m]).abs().mean())


def _pca_rank_variables(train_df: pd.DataFrame, pool: list[str]) -> list[str]:
    x = pd.DataFrame(index=train_df.index)
    for c in pool:
        s = pd.to_numeric(train_df.get(c), errors="coerce")
        med = float(s.median()) if pd.notna(s.median()) else 0.0
        s = s.fillna(med)
        sd = float(s.std(ddof=0))
        if abs(sd) < 1e-9:
            sd = 1.0
        x[c] = (s - float(s.mean())) / sd

    max_comp = max(1, min(len(pool), len(x) - 1))
    pca = PCA(n_components=max_comp, svd_solver="full")
    pca.fit(x.to_numpy(dtype=float))
    cum = np.cumsum(pca.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cum, 0.95) + 1)
    n_keep = max(1, min(n_keep, max_comp))

    load = np.abs(pca.components_[:n_keep, :]).T
    w = pca.explained_variance_ratio_[:n_keep]
    score = load @ w
    ranked = sorted(zip(pool, score), key=lambda kv: kv[1], reverse=True)
    return [name for name, _ in ranked[: max(3, min(6, len(ranked)))]]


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
        regime_df["avg_linear_slope_target"] = pd.to_numeric(regime_df["htc_linear_slope_per_day"], errors="coerce")
        regime_by_heater[heater_id] = regime_df
        heater_ts_by_id[heater_id] = heater_ts

    base_df = regime_by_heater[BASE_HEATER_ID].copy()

    configs = [
        ("start_model", "actual_start_value", START_FEATURES, TargetTransform("log1p_pos")),
        ("max_htc_model", "htc_max_value", MAXHT_FEATURE_POOL, TargetTransform("log1p_pos")),
        ("avg_slope_model", "avg_linear_slope_target", AVG_SLOPE_FEATURES, TargetTransform("signed_log1p")),
    ]

    payloads: dict[str, dict[str, object]] = {}
    selection_rows: list[dict[str, object]] = []

    for model_name, target_col, pool, transform in configs:
        fit_df = base_df.loc[pd.to_numeric(base_df[target_col], errors="coerce").notna()].copy()
        selected_features = _pca_rank_variables(fit_df, pool)
        model = PCASignificantNonlinearModel(features=selected_features, transform=transform).fit(fit_df, target_col)

        train_pred = model.predict(fit_df)
        train_r2 = _r2(fit_df[target_col], train_pred)
        (OUTPUT_DIR / f"{model_name}_equation.txt").write_text(model.equation_text(model_name, target_col, train_r2), encoding="utf-8")

        payloads[model_name] = {
            "target_col": target_col,
            "model": model,
            "selected_features": selected_features,
            "train_r2": train_r2,
            "alpha": model.alpha,
            "significant_terms": ", ".join(model.kept_term_names),
        }

        selection_rows.append(
            {
                "model_name": model_name,
                "target_col": target_col,
                "selected_variables_from_pca": ", ".join(selected_features),
                "selected_alpha": model.alpha,
                "significant_terms": ", ".join(model.kept_term_names),
                "train_r2_on_16A": train_r2,
            }
        )

    pd.DataFrame(selection_rows).to_csv(OUTPUT_DIR / "pca_selected_variables.csv", index=False)

    transfer_rows: list[dict[str, object]] = []
    plot_payload: dict[str, pd.DataFrame] = {}
    r2_plot: dict[str, tuple[float, float]] = {}

    for heater_id in HEATER_IDS:
        out = regime_by_heater[heater_id].copy()
        out["pred_start_htc"] = payloads["start_model"]["model"].predict(out)
        out["pred_max_htc"] = payloads["max_htc_model"]["model"].predict(out)
        out["pred_avg_linear_slope_per_day"] = payloads["avg_slope_model"]["model"].predict(out)
        out["pred_avg_decay_slope_per_day"] = out["pred_avg_linear_slope_per_day"]

        start_r2 = _r2(out["actual_start_value"], out["pred_start_htc"])
        max_r2 = _r2(out["htc_max_value"], out["pred_max_htc"])
        slope_r2 = _r2(out["avg_linear_slope_target"], out["pred_avg_linear_slope_per_day"])

        transfer_rows.append(
            {
                "heater_id": heater_id,
                "source_heater_id": BASE_HEATER_ID,
                "start_r_squared": start_r2,
                "max_htc_r_squared": max_r2,
                "avg_slope_r_squared": slope_r2,
                "start_mae": _mae(out["actual_start_value"], out["pred_start_htc"]),
                "max_htc_mae": _mae(out["htc_max_value"], out["pred_max_htc"]),
                "avg_slope_mae": _mae(out["avg_linear_slope_target"], out["pred_avg_linear_slope_per_day"]),
                "n_regimes": int(len(out)),
            }
        )

        out.to_csv(OUTPUT_DIR / f"{heater_id}_transfer_from_{BASE_HEATER_ID}_pca_nonlinear_dataset.csv", index=False)

        plot_payload[heater_id] = out
        r2_plot[heater_id] = (start_r2, slope_r2)

        _plot_combined_htc_decay_avg(
            out,
            heater_ts_by_id[heater_id],
            heater_id,
            PLOT_DIR / f"{heater_id}_transfer_from_{BASE_HEATER_ID}_decay_per_regime_avg.png",
            title_suffix=f"{BASE_HEATER_ID} PCA nonlinear transfer",
            start_r_squared=start_r2,
            slope_r_squared=slope_r2,
        )

    pd.DataFrame(transfer_rows).to_csv(OUTPUT_DIR / f"heater_transferability_from_{BASE_HEATER_ID}_pca_nonlinear.csv", index=False)

    _plot_multi_heater_panel_avg(
        plot_payload,
        heater_ts_by_id,
        PLOT_DIR / f"train_A_transferability_from_{BASE_HEATER_ID}_decay_panels_avg.png",
        title_suffix=f"{BASE_HEATER_ID} PCA nonlinear transfer",
        r_squared_by_heater=r2_plot,
    )

    print("Empirical-style PCA nonlinear v3 complete.")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
