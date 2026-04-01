"""
Train-A XGBoost analysis (all heaters 11A–19A).

Trains a single XGBoost model on the full A train, reports performance
split by HP (16A–19A) and LP (11A–15A) pressure groups, then evaluates
transferability to Trains B, C and D.
"""

import sys
import pathlib

import matplotlib.pyplot as plt
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
ML_DIR = pathlib.Path(__file__).resolve().parent
OUTPUT_DIR = ML_DIR / 'outputs' / 'train_A'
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

# ── Train A heater structure ─────────────────────────────────────
TRAIN = 'A'
LP_HEATERS = [f'{n}{TRAIN}' for n in range(11, 16)]   # 11A–15A
HP_HEATERS = [f'{n}{TRAIN}' for n in range(16, 20)]    # 16A–19A
TRAIN_A_HEATERS = LP_HEATERS + HP_HEATERS               # all 9

# Transfer targets: other trains
TRANSFER_TRAINS = {
    'B': [f'{n}B' for n in range(11, 20)],
    'C': [f'{n}C' for n in range(11, 20)],
    'D': [f'{n}D' for n in range(16, 20)],  # D has HP only
}
TRANSFER_TARGETS = [hid for ids in TRANSFER_TRAINS.values() for hid in ids]

PLOT_START_DATE = '2025-01-01'


def _load_linear_reference_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    empirical_dir = ROOT / 'dataanalysis' / 'empirical_model_development'
    comparison = pd.read_csv(empirical_dir / 'heater_feature_set_comparison.csv')
    transfer = pd.read_csv(empirical_dir / 'heater_transferability_from_16A.csv')
    return (
        comparison.loc[comparison['heater_id'].isin(TRAIN_A_HEATERS)].copy(),
        transfer.copy(),
    )


def _write_summary_markdown(
    train_result: dict,
    heater_stats: pd.DataFrame,
    regime_stats: pd.DataFrame,
    transfer_results: dict[str, dict],
    transfer_summary: pd.DataFrame,
    transfer_regimes: pd.DataFrame,
    linear_reference: pd.DataFrame,
    linear_transfer_reference: pd.DataFrame,
) -> None:
    summary_path = OUTPUT_DIR / 'xgb_train_A_summary.md'
    heater_table = scope_heater_summary(train_result).round(4)

    # HP / LP breakdown
    hp_stats = heater_stats[heater_stats['heater_id'].isin(HP_HEATERS)]
    lp_stats = heater_stats[heater_stats['heater_id'].isin(LP_HEATERS)]

    lines = [
        '# Train A XGBoost Summary',
        '',
        '## Train A Model (HP + LP)',
        '',
        '### Overall',
        '',
        scope_comparison_table([train_result]).round(4).to_string(index=False),
        '',
        '### Per-heater summary',
        '',
        heater_table.to_string(index=False),
        '',
        '### HP heaters (16A–19A)',
        '',
        hp_stats.round(4).to_string(index=False) if not hp_stats.empty else '(no data)',
        '',
        '### LP heaters (11A–15A)',
        '',
        lp_stats.round(4).to_string(index=False) if not lp_stats.empty else '(no data)',
        '',
        '## Transferability to Other Trains',
        '',
        transfer_summary.round(4).to_string(index=False),
        '',
        '## Linear-Model Reference (Train A)',
        '',
        linear_reference.round(4).to_string(index=False),
        '',
        '## Linear-Model Transfer Reference from 16A',
        '',
        linear_transfer_reference.round(4).to_string(index=False),
        '',
    ]
    summary_path.write_text('\n'.join(lines), encoding='utf-8')
    print(f"Saved -> {summary_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    #  Train on entire A train (HP + LP)
    # ==================================================================
    print(f'Training XGBoost on full Train {TRAIN}: {TRAIN_A_HEATERS}')
    print(f'  HP: {HP_HEATERS}')
    print(f'  LP: {LP_HEATERS}')
    train_result = fit_xgb_scope(TRAIN_A_HEATERS, scope_label=f'train_{TRAIN}')

    # per-heater stats
    heater_stats_rows = []
    regime_stats_rows = []
    for hid in train_result['heater_ids']:
        h_overall, h_regimes = heater_statistical_breakdown(train_result, hid)
        pressure = 'HP' if hid in HP_HEATERS else 'LP'
        h_overall.insert(1, 'pressure_group', pressure)
        heater_stats_rows.append(h_overall)
        h_regimes = h_regimes.copy()
        h_regimes.insert(0, 'heater_id', hid)
        h_regimes.insert(1, 'pressure_group', pressure)
        regime_stats_rows.append(h_regimes)

    heater_stats = pd.concat(heater_stats_rows, ignore_index=True)
    regime_stats = pd.concat(regime_stats_rows, ignore_index=True)

    print(f'\nTrain {TRAIN} fit summary')
    print(scope_comparison_table([train_result]).round(4).to_string(index=False))
    print('\nPer-heater:')
    print(scope_heater_summary(train_result).round(4).to_string(index=False))
    print('\nHP heaters:')
    print(heater_stats[heater_stats['pressure_group'] == 'HP'].round(4).to_string(index=False))
    print('\nLP heaters:')
    print(heater_stats[heater_stats['pressure_group'] == 'LP'].round(4).to_string(index=False))

    # --- plots for Train A training ---
    plot_scope_per_heater(
        train_result,
        save_path=PLOT_DIR / 'xgb_train_A_fit.png',
    )
    plot_feature_importance(
        train_result,
        save_path=PLOT_DIR / 'xgb_train_A_feature_importance.png',
    )
    for hid in train_result['heater_ids']:
        plot_empirical_style_heater_comparison(
            train_result,
            hid,
            save_path=PLOT_DIR / f'xgb_train_A_{hid}_comparison.png',
            plot_start_date=PLOT_START_DATE,
        )
        plot_scope_regimes(
            train_result,
            hid,
            save_path=PLOT_DIR / f'xgb_train_A_{hid}_regimes.png',
        )

    # ==================================================================
    #  Transferability to other trains (B, C, D)
    # ==================================================================
    transfer_results = {}
    transfer_overall_rows = []
    transfer_regime_rows = []

    for train_letter, target_ids in TRANSFER_TRAINS.items():
        print(f'\nTransferring Train {TRAIN} model → Train {train_letter}: {target_ids}')
        t_result = apply_xgb_model_to_heaters(
            train_result['model'],
            source_heater_id=TRAIN_A_HEATERS[0],  # representative source
            target_heater_ids=target_ids,
            scope_label=f'transfer_{TRAIN}_to_{train_letter}',
        )
        transfer_results[train_letter] = t_result

        for target in t_result['heater_ids']:
            h_overall, h_regimes = heater_statistical_breakdown(t_result, target)
            pressure = 'HP' if int(target[:-1]) >= 16 else 'LP'
            h_overall.insert(1, 'source_train', TRAIN)
            h_overall.insert(2, 'target_train', train_letter)
            h_overall.insert(3, 'pressure_group', pressure)
            transfer_overall_rows.append(h_overall)
            h_regimes = h_regimes.copy()
            h_regimes.insert(0, 'heater_id', target)
            h_regimes.insert(1, 'source_train', TRAIN)
            h_regimes.insert(2, 'target_train', train_letter)
            h_regimes.insert(3, 'pressure_group', pressure)
            transfer_regime_rows.append(h_regimes)

        # per-train panel plot
        plot_empirical_style_panel(
            t_result,
            save_path=PLOT_DIR / f'xgb_train_A_transfer_to_{train_letter}_panel.png',
            plot_start_date=PLOT_START_DATE,
        )

    transfer_summary = pd.concat(transfer_overall_rows, ignore_index=True)
    transfer_regimes = pd.concat(transfer_regime_rows, ignore_index=True)

    # ==================================================================
    #  Save outputs
    # ==================================================================
    linear_reference, linear_transfer_reference = _load_linear_reference_tables()

    heater_stats.to_csv(OUTPUT_DIR / 'xgb_train_A_heater_stats.csv', index=False)
    regime_stats.to_csv(OUTPUT_DIR / 'xgb_train_A_regime_stats.csv', index=False)
    transfer_summary.to_csv(OUTPUT_DIR / 'xgb_train_A_transferability_stats.csv', index=False)
    transfer_regimes.to_csv(OUTPUT_DIR / 'xgb_train_A_transferability_regime_stats.csv', index=False)
    linear_reference.to_csv(OUTPUT_DIR / 'xgb_train_A_linear_reference.csv', index=False)
    linear_transfer_reference.to_csv(OUTPUT_DIR / 'xgb_train_A_linear_transfer_reference.csv', index=False)

    _write_summary_markdown(
        train_result=train_result,
        heater_stats=heater_stats,
        regime_stats=regime_stats,
        transfer_results=transfer_results,
        transfer_summary=transfer_summary,
        transfer_regimes=transfer_regimes,
        linear_reference=linear_reference,
        linear_transfer_reference=linear_transfer_reference,
    )

    print('\nTransfer summary')
    print(transfer_summary.round(4).to_string(index=False))
    plt.show()
    print('\nDone.')


if __name__ == '__main__':
    main()
