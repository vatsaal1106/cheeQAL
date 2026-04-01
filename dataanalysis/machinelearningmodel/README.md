# Machine Learning Model — XGBoost HTC Decay & Optimisation

This folder contains the XGBoost-based heat transfer coefficient (HTC) modelling and acid-shot strategy optimisation for QAL alumina plant heaters.

---

## Folder Contents

| File | Role |
|---|---|
| `XGBoost_H_16A.py` | Single-heater analysis (heater 16A only) |
| `XGBoost_ALL.py` | Multi-scope analysis across all heater groups |
| `benoptimizer.py` | Acid-shot strategy optimiser using XGBoost trajectories |
| `../bensmodel.py` | Shared model library (imported by all three scripts above) |

---

## File Descriptions

### `bensmodel.py` (shared library — lives in `dataanalysis/`)

The core library. All three scripts above import from it. Contains:

- **Feature engineering** — builds a feature matrix from a daily HTC time series:
  - Lag features: HTC values 1, 2, 3 and 7 days ago
  - Rolling means: 3-day, 7-day and 14-day windows
  - Calendar features: day of week, day of year
  - Trend feature: days elapsed since heater start
  - Regime and heater ID categorical encodings

- **`fit_xgb_scope(heater_ids, scope_label)`** — trains one global XGBRegressor on all heaters in the given list, then computes per-heater fitted values, forecasts and error metrics. Returns a results dict.

- **Plotting functions** — `plot_scope_per_heater`, `plot_scope_regimes`, `plot_feature_importance`, `plot_scope_comparison`

- **Summary tables** — `scope_heater_summary`, `scope_comparison_table`

- **Heater group definitions:**
  ```python
  HEATER_GROUPS = {
      'hp_train_a': ['16A', '17A', '18A', '19A'],
      'hp':         ['16A'...'19D'],   # all 16 HP heaters
      'all':        ['11A'...'19D'],   # all 36 LP + HP heaters
  }
  ```

---

### `XGBoost_H_16A.py` — Single-heater analysis

Trains an XGBoost model on **heater 16A data only**, giving a heater-specific view of the decay behaviour.

**Outputs saved to `data/processed/`:**
- `xgb_16A_fit.png` — full time-series: observed vs XGBoost fit + 30-day forecast
- `xgb_16A_regimes.png` — per-regime subplot grid showing fit quality in each operating regime
- `xgb_16A_feature_importance.png` — ranked feature importances

**How to adapt:**
- Change `HEATER_ID = '16A'` to any valid heater ID (e.g. `'17A'`, `'18B'`)
- Valid IDs: LP heaters `'11A'`–`'15D'`, HP heaters `'16A'`–`'19D'`

---

### `XGBoost_ALL.py` — Multi-scope analysis

Trains **one XGBoost model per scope** across three heater groupings and compares their generalisation.

**Scopes run:** `hp_train_a` → `hp` → `all`

**Outputs saved to `data/processed/`:**
- `xgb_{scope}_per_heater.png` — per-heater observed/fit/forecast grid for each scope
- `xgb_{scope}_16A_regimes.png` — per-regime breakdown for heater 16A (reference)
- `xgb_{scope}_feature_importance.png` — feature importances per scope
- `xgb_scope_comparison.png` — grouped bar chart comparing MAE/RMSE across all scopes

**How to adapt:**
- Change `SCOPES_TO_RUN` in `bensmodel.py` to run only specific scopes
- Add a new scope to `HEATER_GROUPS` in `bensmodel.py`:
  ```python
  HEATER_GROUPS['train_b'] = ['16B', '17B', '18B', '19B']
  ```
- Change `FORECAST_DAYS` in `bensmodel.py` to forecast further ahead (default: 30 days)
- Tune XGBoost hyperparameters via `XGB_PARAMS` in `bensmodel.py`

---

### `benoptimizer.py` — Acid-shot strategy optimiser

Uses the XGBoost model trained on `hp_train_a` heaters to **optimise the acid-shot maintenance strategy** over a 365-day year.

**Decision variables:**
- `htc_floor` (W/m²K) — the HTC level that triggers a shutdown for an acid shot
- `days_off` (days) — number of days the heater is offline per acid shot

**Objective:** maximise annual-average HTC (offline days count as HTC = 0)

**How it works:**
1. Trains XGBoost on hp_train_a heaters
2. Extracts one decay trajectory per historical operating regime (fitted values, not raw data)
3. Sets an upper bound on `htc_floor` at the 25th percentile of trajectory starting HTCs — this prevents the degenerate solution where the floor is above all trajectories and the heater is always offline
4. Runs `scipy.optimize.differential_evolution` to find the optimal `(htc_floor, days_off)` pair
5. Simulates a 365-day year using stochastic draws from the trajectory library to evaluate each candidate

**Outputs saved to `data/processed/`:**
- `optimiser_annual_profile_xgb.png` — daily HTC over the full year + cumulative average
- `optimiser_cycle_profile_xgb.png` — mean representative cycle (online run → acid shot → offline)
- `optimiser_trajectories_xgb.png` — all extracted decay trajectories + mean + optimal floor

**How to adapt:**
- Change `SCOPE_NAME` to use a broader-trained model:
  ```python
  SCOPE_NAME = 'hp'   # or 'all'
  ```
- Change `FLOOR_CAP_PCT` to tighten/loosen the upper bound constraint (default: `25`, i.e. 25th percentile of seed starting HTCs)
- Change `BOUNDS_OPT` to restrict the search space for `days_off`:
  ```python
  BOUNDS_OPT = [
      (htc_floor_lower, htc_floor_upper),
      (2, 7),   # tighter days_off range
  ]
  ```
- Change `SEED_HTC_MIN` to exclude low-quality regime seeds (default: `50.0` W/m²K)

---

## What is XGBoost?

XGBoost (eXtreme Gradient Boosting) is an ensemble machine learning algorithm that builds a sequence of **decision trees**, where each new tree corrects the errors of the previous ones. It is widely used in engineering and data science for tabular regression and classification tasks.

### How gradient boosting works

1. Start with a simple prediction (e.g. the mean of the target variable)
2. Compute the residuals (errors) between this prediction and the true values
3. Fit a decision tree to those residuals — the tree learns which features explain the remaining error
4. Add this tree's predictions to the running total, scaled by a learning rate
5. Repeat steps 2–4 for `n_estimators` iterations

Each tree improves on the last. The result is a powerful non-linear model that can capture complex patterns in the data.

### Why XGBoost for HTC decay?

- HTC decay is non-linear and non-stationary — simple linear regression cannot capture the complex interactions between lag values, rolling means, day-of-year seasonality and regime transitions
- XGBoost handles mixed numerical features naturally without scaling
- A single global model can be trained across multiple heaters simultaneously, learning shared decay patterns while the heater ID feature allows heater-specific adjustments
- XGBoost is robust to missing data and outliers

### Key hyperparameters (set in `XGB_PARAMS` in `bensmodel.py`)

| Parameter | Default | Effect |
|---|---|---|
| `n_estimators` | 500 | Number of trees. More → better fit but slower and risk of overfitting |
| `max_depth` | 4 | Maximum depth of each tree. Deeper → more complex interactions captured |
| `learning_rate` | 0.05 | Step size for each tree addition. Lower → needs more trees but generalises better |
| `subsample` | 0.8 | Fraction of training rows used per tree. Reduces overfitting |
| `colsample_bytree` | 0.8 | Fraction of features used per tree. Reduces overfitting |
| `min_child_weight` | 2 | Minimum sum of sample weights in a leaf. Higher → more conservative splits |

### Feature importance

XGBoost reports how much each feature contributed to reducing prediction error across all trees. In this model, lag features (especially `lag_1`) and rolling means typically dominate, confirming that recent HTC history is the strongest predictor of tomorrow's HTC.

---

## Running the scripts

All scripts should be run from the `QAL-A/` project root:

```bash
# Single heater
python dataanalysis/machinelearningmodel/XGBoost_H_16A.py

# All scopes
python dataanalysis/machinelearningmodel/XGBoost_ALL.py

# Optimiser
python dataanalysis/machinelearningmodel/benoptimizer.py
```

**Dependencies:** `xgboost`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`
(all listed in `requirements.txt`)
