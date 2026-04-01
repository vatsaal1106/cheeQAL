from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import alumina_optimisation.regime_analysis as ranalysis


def _synthetic_regime_df() -> pd.DataFrame:
    time_index = pd.date_range("2025-01-01", periods=21, freq="D")
    return pd.DataFrame(
        {
            "Time": time_index,
            "OUTLET_TEMP_11A": [20.0] * 7 + [180.0] * 7 + [25.0] * 7,
            "HTC_11A": [5.0] * 7 + [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0] + [4.0] * 7,
        }
    )


def test_build_heater_regime_analysis_finds_expected_windows() -> None:
    analysis = ranalysis.build_heater_regime_analysis(_synthetic_regime_df())

    regimes = analysis["train_regimes"]
    assert len(regimes) == 3

    assert regimes[0]["train"] == "A"
    assert regimes[0]["regime_state"] == "off"
    assert regimes[0]["start_time"] == "2025-01-01T00:00:00"
    assert regimes[0]["stop_time"] == "2025-01-07T00:00:00"

    assert regimes[1]["regime_state"] == "on"
    assert regimes[1]["start_time"] == "2025-01-08T00:00:00"
    assert regimes[1]["stop_time"] == "2025-01-14T00:00:00"
    assert regimes[1]["point_count"] == 7

    assert regimes[2]["regime_state"] == "off"
    assert regimes[2]["start_time"] == "2025-01-15T00:00:00"
    assert regimes[2]["stop_time"] == "2025-01-21T00:00:00"


def test_build_heater_regime_analysis_calculates_decay_metrics() -> None:
    analysis = ranalysis.build_heater_regime_analysis(_synthetic_regime_df())
    metric = next(row for row in analysis["heater_regime_metrics"] if row["heater_id"] == "11A" and row["is_on"])

    assert metric["htc_start_value"] == 100.0
    assert metric["htc_end_value"] == 40.0
    assert metric["htc_absolute_change"] == -60.0
    assert metric["htc_simple_change_per_day"] == -10.0
    assert abs(metric["htc_linear_slope_per_day"] + 10.0) < 1e-9
    assert abs(metric["htc_linear_decay_rate_per_day"] - 10.0) < 1e-9
    assert metric["htc_linear_fit_r_squared"] == 1.0
    assert metric["htc_exp_decay_constant_per_day"] < 0.0
    assert metric["htc_fit_points"] == 7
    assert metric["htc_linear_slope_ci95_low"] is not None
    assert metric["htc_linear_slope_ci95_high"] is not None


def test_decay_regression_excludes_zeros() -> None:
    df = _synthetic_regime_df()
    df.loc[df["Time"] == "2025-01-11", "HTC_11A"] = 0.0
    analysis = ranalysis.build_heater_regime_analysis(df)
    metric = next(row for row in analysis["heater_regime_metrics"] if row["heater_id"] == "11A" and row["is_on"])

    assert metric["htc_fit_points"] == 6
    assert metric["htc_zero_excluded_points"] == 1
    assert metric["htc_linear_slope_per_day"] < 0.0
    assert metric["htc_linear_slope_per_day"] > -20.0


def test_attach_heater_regime_analysis_to_bundle(tmp_path: Path) -> None:
    analysis = ranalysis.build_heater_regime_analysis(_synthetic_regime_df())
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps({"datasets": {"heater_records": []}}), encoding="utf-8")

    original_dir = ranalysis.DATA_PROCESSED_DIR
    try:
        ranalysis.DATA_PROCESSED_DIR = tmp_path
        out = ranalysis.attach_heater_regime_analysis_to_bundle(
            analysis,
            bundle_filename="bundle.json",
            plot_paths=[tmp_path / "plot_a.png"],
        )
    finally:
        ranalysis.DATA_PROCESSED_DIR = original_dir

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert "analysis" in payload
    assert "heater_regime_decay" in payload["analysis"]
    assert payload["analysis"]["heater_regime_plot_paths"] == [str(tmp_path / "plot_a.png")]
    assert payload["analysis"]["heater_regime_plot_index"]["plot_a"] == str(tmp_path / "plot_a.png")
