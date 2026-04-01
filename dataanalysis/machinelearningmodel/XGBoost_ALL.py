"""
Multi-scope XGBoost analysis — HP Train A / All HP / All Heaters

Trains one XGBoost model per scope, then for each scope produces:
    1. Per-heater grid:    observed vs fit + forecast for every heater
    2. Regime breakdown:   per-regime fit for heater 16A (reference heater)
    3. Feature importance: ranked feature importances for the scope model

Then produces a cross-scope comparison (MAE / RMSE bar chart).

All plots are saved to data/processed/.
"""

import sys
import pathlib
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]   # QAL-A/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'dataanalysis'))

from bensmodel import (
    fit_xgb_scope,
    HEATER_GROUPS,
    SCOPES_TO_RUN,
    plot_scope_per_heater,
    plot_scope_regimes,
    plot_feature_importance,
    plot_scope_comparison,
    scope_heater_summary,
    scope_comparison_table,
)
from alumina_optimisation.paths import DATA_PROCESSED_DIR

# ── run all scopes ─────────────────────────────────────────────────────────────
all_results = []

for scope_name in SCOPES_TO_RUN:
    heater_ids = HEATER_GROUPS[scope_name]
    print(f"\n{'='*60}")
    print(f"  Scope: {scope_name}  ({len(heater_ids)} heaters requested)")
    print(f"{'='*60}")

    result = fit_xgb_scope(heater_ids, scope_name)
    all_results.append(result)

    print(f"\n  Overall  MAE={result['overall_mae']:.4f}  "
          f"RMSE={result['overall_rmse']:.4f}")
    print('\n  Per-heater summary:')
    print(scope_heater_summary(result).to_string(index=False))

    # 1. Per-heater fit overview
    plot_scope_per_heater(
        result,
        save_path=DATA_PROCESSED_DIR / f'xgb_{scope_name}_per_heater.png',
    )

    # 2. Per-regime detail for heater 16A (reference heater)
    if '16A' in result['heaters']:
        plot_scope_regimes(
            result, '16A',
            save_path=DATA_PROCESSED_DIR / f'xgb_{scope_name}_16A_regimes.png',
        )

    # 3. Feature importance
    plot_feature_importance(
        result,
        save_path=DATA_PROCESSED_DIR / f'xgb_{scope_name}_feature_importance.png',
    )

# ── cross-scope comparison ─────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("  Cross-scope comparison")
print(f"{'='*60}")
print(scope_comparison_table(all_results).to_string(index=False))

plot_scope_comparison(
    all_results,
    save_path=DATA_PROCESSED_DIR / 'xgb_scope_comparison.png',
)

plt.show()
print('Done.')
