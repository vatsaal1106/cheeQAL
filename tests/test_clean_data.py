import pandas as pd

import alumina_optimisation.clean_data as cdata


def test_resolve_excel_path_prefers_extended_updated_and_new_sources(tmp_path) -> None:
    data_raw = tmp_path / "data_raw"
    data_raw.mkdir()

    old_htc = data_raw / "HTC Data VALUES.xlsx"
    new_htc = data_raw / "HTC Data VALUES EXTENDED.xlsx"
    old_si = data_raw / "Si Solids and MaxHT VALUES.xlsx"
    new_si = data_raw / "Si Solids and MaxHT VALUES UPDATED.xlsx"
    old_acid = data_raw / "Acid Shot History_2022_backup.xlsm"
    new_acid = data_raw / "Acid Shot History.xlsm"

    for path in [old_htc, new_htc, old_si, new_si, old_acid, new_acid]:
        path.write_bytes(b"test")

    assert cdata._resolve_excel_path("HTC Data VALUES.xlsx", raw_dir=data_raw) == new_htc
    assert cdata._resolve_excel_path("Si Solids and MaxHT VALUES.xlsx", raw_dir=data_raw) == new_si
    assert cdata._resolve_excel_path("Acid Shot History_2022_backup.xlsm", raw_dir=data_raw) == new_acid


def test_resolve_excel_path_ignores_excel_lockfiles(tmp_path) -> None:
    data_raw = tmp_path / "data_raw"
    data_raw.mkdir()
    lock_file = data_raw / "~$HTC Data VALUES.xlsx"
    real_file = data_raw / "HTC Data VALUES.xlsx"
    lock_file.write_bytes(b"lock")
    real_file.write_bytes(b"real")

    assert cdata._resolve_excel_path("HTC Data VALUES.xlsx", raw_dir=data_raw) == real_file


def test_clean_iqr_removes_outlier() -> None:
    df = pd.DataFrame({"Time": pd.date_range("2026-01-01", periods=4), "HTC_11A": [10.0, 11.0, 12.0, 100.0]})
    cleaned = cdata.clean_iqr(df, columns=["HTC_11A"])
    assert len(cleaned) == 3
    assert cleaned["HTC_11A"].max() == 12.0


def test_regime_hampel_removes_relative_spike_from_zero_baseline() -> None:
    df = pd.DataFrame(
        {
            "Time": pd.date_range("2026-01-01", periods=7, freq="D"),
            "HTC_11A": [0.0, 0.0, 0.0, 1800.0, 0.0, 0.0, 0.0],
        }
    )
    regime_id = pd.Series([0] * len(df), dtype="int64")
    cleaned, changed = cdata._apply_regime_hampel(
        df,
        ["HTC_11A"],
        regime_id,
        window_size=5,
        n_sigma=3.5,
        preserve_zeros=True,
        passes=2,
        max_relative_deviation=0.35,
        relative_scale_floor=50.0,
    )
    assert changed >= 1
    assert cleaned.loc[3, "HTC_11A"] == 0.0


def test_load_htc_outlet_scope() -> None:
    df = cdata.load_htc_outlet_heaters_df("HTC Data VALUES.xlsx")
    expected = {"Time"}
    expected.update({f"HTC_{h}" for h in cdata.TARGET_HEATER_IDS})
    expected.update({f"OUTLET_TEMP_{h}" for h in cdata.TARGET_HEATER_IDS})
    assert set(df.columns) == expected
    assert len(df.columns) == 1 + 2 * len(cdata.TARGET_HEATER_IDS)


def test_load_clean_htc_outlet_runs() -> None:
    df = cdata.load_clean_htc_outlet_heaters_df("HTC Data VALUES.xlsx")
    assert "Time" in df.columns
    assert len(df) > 0


def test_load_u2_daily_pump_flows_scope() -> None:
    df = cdata.load_u2_daily_pump_flows_df("U2_1day_average (1).xlsx")
    assert list(df.columns) == ["Time", "U2_EAST_PUMP_FLOW", "U2_WEST_PUMP_FLOW"]
    assert len(df) > 0


def test_load_days_online_scope() -> None:
    df = cdata.load_days_online_heaters_df("HTC Data VALUES.xlsx")
    assert "Time" in df.columns
    assert "DAYS_ONLINE_11A" in df.columns
    assert len(df) > 0


def test_load_process_metrics_scope() -> None:
    df = cdata.load_process_metrics_df()
    expected = {
        "Time",
        "avg_liquor_solids_g_l",
        "avg_liquor_caustic_ratio",
        "avg_liquor_ac_g_l",
        "avg_steam_600kpa_mono_tph",
    }
    assert expected.issubset(df.columns)
    assert len(df) > 0


def test_heat_exchanger_name_map_complete() -> None:
    assert set(cdata.HEAT_EXCHANGER_NAME_MAP.keys()) == set(cdata.TARGET_HEATER_IDS)
    assert cdata.HEAT_EXCHANGER_NAME_MAP["11A"] == "Heat Exchanger 11, Train A"
    assert "HTC_11A" in cdata.HEAT_EXCHANGER_COLUMN_MAP


def test_acid_shot_load_and_clean_runs() -> None:
    raw = cdata.load_acid_shot_history_df("Acid Shot History_2022_backup.xlsm")
    cleaned, stats = cdata.clean_acid_shot_history_df(raw, iqr_multiplier=1.5)
    enriched = cdata.enrich_acid_shot_history_df(cleaned)
    unit2_all = cdata.unit2_acid_shots_df(enriched)
    unit2_only = cdata.unit2_heater_11_19_acid_shots_df(enriched)
    assert len(raw) > 0
    assert len(cleaned) == len(raw)
    assert "shot" in cleaned.columns
    assert "dol" in cleaned.columns
    assert "acid_removed_values" in stats
    assert "heater_ids" in enriched.columns
    assert "is_unit2" in enriched.columns
    assert "is_unit2_heater_11_19" in enriched.columns
    assert len(unit2_all) > 0
    assert unit2_all["is_unit2"].all()
    assert len(unit2_only) > 0
    assert unit2_only["is_unit2_heater_11_19"].all()


def test_pipeline_not_too_smoothed() -> None:
    result = cdata.run_default_pipeline(
        filename="HTC Data VALUES.xlsx",
        acid_filename="Acid Shot History_2022_backup.xlsm",
        iqr_multiplier=1.5,
        max_removed_fraction=0.35,
    )
    assert result["heater_smoothing_guard"]["pass"] is True
    assert result["acid_smoothing_guard"]["pass"] is True
    assert set(result["train_frames"].keys()) == set(cdata.TRAINS)
    assert result["heater_frame_json_path"].name == "heater_frame_records.json"
    assert result["heater_grouped_json_path"].name == "heater_frames_by_heater.json"
    assert result["plant_daily_json_path"].name == "plant_daily_metrics.json"
    assert result["acid_unit2_all_rows"] > 0
    assert result["acid_unit2_rows"] > 0


def test_decode_shot_code_maps_unit2_heaters() -> None:
    hp = cdata._decode_shot_code("CH2")
    lp = cdata._decode_shot_code("CL2")
    evap = cdata._decode_shot_code("AEVAP")

    assert hp["pressure_side"] == "HP"
    assert hp["unit_number"] == 2
    assert hp["heater_ids"] == ["16C", "17C", "18C", "19C"]
    assert hp["is_unit2_heater_11_19"] is True

    assert lp["pressure_side"] == "LP"
    assert lp["heater_ids"] == ["11C", "12C", "13C", "14C", "15C"]
    assert lp["is_unit2_heater_11_19"] is True

    assert evap["plant_area"] == "EVAP"
    assert evap["heater_ids"] == []
    assert evap["is_unit2_heater_11_19"] is False


def test_u2_pump_flow_cleaning_is_regime_aware_and_preserves_transition() -> None:
    time_index = pd.date_range("2025-01-01", periods=15, freq="D")
    heater_df = pd.DataFrame({"Time": time_index})
    u2_df = pd.DataFrame(
        {
            "Time": time_index,
            "U2_EAST_PUMP_FLOW": [
                1300.0,
                1310.0,
                1295.0,
                1288.0,
                4000.0,
                1305.0,
                1298.0,
                600.0,
                5.0,
                4.0,
                3.0,
                2.0,
                2.0,
                1.0,
                1.0,
            ],
            "U2_WEST_PUMP_FLOW": [
                2.0,
                1.5,
                1.0,
                2.5,
                1.2,
                1.1,
                2.0,
                500.0,
                1400.0,
                1410.0,
                1395.0,
                4500.0,
                1405.0,
                1398.0,
                1412.0,
            ],
        }
    )

    _heater_clean, u2_clean, stats = cdata.clean_htc_outlet_u2_by_regime(
        heater_df=heater_df,
        u2_df=u2_df,
        u2_window_size=5,
        u2_n_sigma=1.5,
    )

    assert stats["u2_flow_regimes"]["windows"] >= 3
    assert stats["u2_flow_regimes"]["regime_state_points"]["transition"] >= 1
    assert u2_clean.loc[7, "U2_EAST_PUMP_FLOW"] == 600.0
    assert u2_clean.loc[7, "U2_WEST_PUMP_FLOW"] == 500.0
    assert u2_clean.loc[4, "U2_EAST_PUMP_FLOW"] != 4000.0
    assert u2_clean.loc[11, "U2_WEST_PUMP_FLOW"] != 4500.0
