import alumina_optimisation.clean_data as cdata
import alumina_optimisation.data_structs as dstruct


def test_split_heater_df_by_train() -> None:
    df = cdata.load_clean_htc_outlet_heaters_df("HTC Data VALUES.xlsx")
    per_train = cdata.split_heater_df_by_train(df)
    assert set(per_train.keys()) == set(cdata.TRAINS)
    for train, frame in per_train.items():
        assert "Time" in frame.columns
        assert all(col.endswith(train) or col == "Time" for col in frame.columns)


def test_load_global_data_structs() -> None:
    cdata.run_default_pipeline(
        filename="HTC Data VALUES.xlsx",
        acid_filename="Acid Shot History_2022_backup.xlsm",
        iqr_multiplier=1.5,
        output_bundle_filename="cleaned_data.json",
    )
    bundle = dstruct.load_global_data_structs("cleaned_data.json")
    assert "metadata" in bundle
    assert len(dstruct.HEAT_EXCHANGER_NAME_MAP) == len(cdata.TARGET_HEATER_IDS)
    assert len(dstruct.HEATER_DF) > 0
    assert len(dstruct.ACID_SHOT_DF) > 0
    assert len(dstruct.PROCESS_DAILY_DF) > 0
    assert len(dstruct.HEATER_FRAME_DF) > 0
    assert set(dstruct.HEATER_DF_BY_TRAIN.keys()) == set(cdata.TRAINS)
    assert "11A" in dstruct.HEATER_FRAMES_BY_HEATER
    assert "plant_avg_liquor_solids_g_l" in dstruct.HEATER_FRAME_DF.columns
