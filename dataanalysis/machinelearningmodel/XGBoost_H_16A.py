"""
Single-heater XGBoost analysis for heater 16A.

This script trains a 16A-specific model, saves comparison-ready plots inside
the machinelearningmodel folder, and evaluates how well the same trained model
transfers to other Train A heaters.
"""

import sys
import pathlib

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
ML_DIR = pathlib.Path(__file__).resolve().parent
OUTPUT_DIR = ML_DIR / 'outputs' / '16A'
PLOT_DIR = OUTPUT_DIR / 'plots'

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'dataanalysis'))

from bensmodel import (
    apply_xgb_model_to_heaters,
    fit_xgb_scope,
    heater_statistical_breakdown,
    plot_empirical_style_heater_comparison,
    plot_empirical_style_panel,
    plot_feature_importance,
    plot_scope_per_heater,
    plot_scope_regimes,
    scope_heater_summary,
    scope_comparison_table,
)

HEATER_ID = '16A'
TRANSFER_TARGETS = ['17A', '18A', '19A']
PLOT_START_DATE = '2025-01-01'


def _load_linear_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    empirical_dir = ROOT / 'dataanalysis' / 'empirical_model_development'
    comparison = pd.read_csv(empirical_dir / 'heater_feature_set_comparison.csv')
    transfer = pd.read_csv(empirical_dir / 'heater_transferability_from_16A.csv')
    return (
        comparison.loc[comparison['heater_id'] == HEATER_ID].copy(),
        transfer.copy(),
    )


def _write_summary_markdown(
    single_result: dict,
    single_overall: pd.DataFrame,
    transfer_result: dict,
    transfer_summary: pd.DataFrame,
    linear_reference: pd.DataFrame,
    linear_transfer_reference: pd.DataFrame,
) -> None:
    summary_path = OUTPUT_DIR / 'xgb_16A_summary.md'
    single_heater_table = scope_heater_summary(single_result).round(4)
    transfer_scope_table = scope_comparison_table([transfer_result]).round(4)

    lines = [
        '# Heater 16A XGBoost Summary',
        '',
        '## 16A-Specific Model',
        '',
        single_overall.round(4).to_string(index=False),
        '',
        'Per-heater summary:',
        '',
        single_heater_table.to_string(index=False),
        '',
        '## Transferability from 16A Model',
        '',
        transfer_scope_table.to_string(index=False),
        '',
        transfer_summary.round(4).to_string(index=False),
        '',
        '## Linear-Model Reference for 16A',
        '',
        linear_reference.round(4).to_string(index=False),
        '',
        '## Linear-Model Transfer Reference from 16A',
        '',
        linear_transfer_reference.round(4).to_string(index=False),
        '',
        '## Output Files',
        '',
        '- `plots/xgb_16A_empirical_style_comparison.png`',
        '- `plots/xgb_16A_fit.png`',
        '- `plots/xgb_16A_regimes.png`',
        '- `plots/xgb_16A_feature_importance.png`',
        '- `plots/xgb_16A_transferability_panel.png`',
        '- `plots/xgb_16A_transfer_to_17A.png`',
        '- `plots/xgb_16A_transfer_to_18A.png`',
        '- `plots/xgb_16A_transfer_to_19A.png`',
        '- `xgb_16A_heater_stats.csv`',
        '- `xgb_16A_regime_stats.csv`',
        '- `xgb_16A_transferability_stats.csv`',
        '- `xgb_16A_transferability_regime_stats.csv`',
        '- `xgb_16A_linear_reference.csv`',
        '- `xgb_16A_linear_transfer_reference.csv`',
        '',
    ]
    summary_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f"Saved -> {summary_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    print(f'Training XGBoost on heater {HEATER_ID} only...')
    single_result = fit_xgb_scope([HEATER_ID], scope_label=f'single_{HEATER_ID}')
    single_overall, single_regimes = heater_statistical_breakdown(single_result, HEATER_ID)

    print('\n16A fit summary')
    print(single_overall.round(4).to_string(index=False))
    print(scope_heater_summary(single_result).round(4).to_string(index=False))

    plot_empirical_style_heater_comparison(
        single_result,
        HEATER_ID,
        save_path=PLOT_DIR / 'xgb_16A_empirical_style_comparison.png',
        plot_start_date=PLOT_START_DATE,
    )
    plot_scope_per_heater(
        single_result,
        save_path=PLOT_DIR / 'xgb_16A_fit.png',
    )
    plot_scope_regimes(
        single_result,
        HEATER_ID,
        save_path=PLOT_DIR / 'xgb_16A_regimes.png',
    )
    plot_feature_importance(
        single_result,
        save_path=PLOT_DIR / 'xgb_16A_feature_importance.png',
    )

    print(f'\nTesting transferability of the {HEATER_ID} model to {TRANSFER_TARGETS}...')
    transfer_result = apply_xgb_model_to_heaters(
        single_result['model'],
        source_heater_id=HEATER_ID,
        target_heater_ids=TRANSFER_TARGETS,
        scope_label='transfer_from_16A_xgb',
    )

    transfer_overall_rows = []
    transfer_regime_rows = []
    for target in transfer_result['heater_ids']:
        heater_overall, heater_regimes = heater_statistical_breakdown(transfer_result, target)
        heater_overall.insert(1, 'source_heater_id', HEATER_ID)
        transfer_overall_rows.append(heater_overall)
        heater_regimes = heater_regimes.copy()
        heater_regimes.insert(0, 'heater_id', target)
        heater_regimes.insert(1, 'source_heater_id', HEATER_ID)
        transfer_regime_rows.append(heater_regimes)
        plot_empirical_style_heater_comparison(
            transfer_result,
            target,
            save_path=PLOT_DIR / f'xgb_16A_transfer_to_{target}.png',
            plot_start_date=PLOT_START_DATE,
        )

    transfer_summary = pd.concat(transfer_overall_rows, ignore_index=True)
    transfer_regimes = pd.concat(transfer_regime_rows, ignore_index=True)

    plot_empirical_style_panel(
        transfer_result,
        save_path=PLOT_DIR / 'xgb_16A_transferability_panel.png',
        plot_start_date=PLOT_START_DATE,
    )

    linear_reference, linear_transfer_reference = _load_linear_reference_tables()

    single_overall.to_csv(OUTPUT_DIR / 'xgb_16A_heater_stats.csv', index=False)
    single_regimes.to_csv(OUTPUT_DIR / 'xgb_16A_regime_stats.csv', index=False)
    transfer_summary.to_csv(OUTPUT_DIR / 'xgb_16A_transferability_stats.csv', index=False)
    transfer_regimes.to_csv(OUTPUT_DIR / 'xgb_16A_transferability_regime_stats.csv', index=False)
    linear_reference.to_csv(OUTPUT_DIR / 'xgb_16A_linear_reference.csv', index=False)
    linear_transfer_reference.to_csv(OUTPUT_DIR / 'xgb_16A_linear_transfer_reference.csv', index=False)

    _write_summary_markdown(
        single_result=single_result,
        single_overall=single_overall,
        transfer_result=transfer_result,
        transfer_summary=transfer_summary,
        linear_reference=linear_reference,
        linear_transfer_reference=linear_transfer_reference,
    )

    print('\nTransfer summary')
    print(transfer_summary.round(4).to_string(index=False))
    plt.show()
    print('\nDone.')


if __name__ == '__main__':
    main()
