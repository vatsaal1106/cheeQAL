from pathlib import Path
from datetime import datetime, timezone
import shutil
import sys
import os
import re
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import alumina_optimisation.clean_data as cdata
import alumina_optimisation.data_structs as dstruct
from alumina_optimisation.paths import DATA_PROCESSED_DIR, DATA_RAW_DIR


PLOTS_DIR = PROJECT_ROOT / "plots"
TRASH_DIR = PROJECT_ROOT / "trash" / "generated_archive"


def _safe_plot_backend() -> None:
    cache_dir = DATA_PROCESSED_DIR / ".plot_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_dir))


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def _print_dataset_summary() -> None:
    heater_df = dstruct.HEATER_DF
    acid_df = dstruct.ACID_SHOT_DF

    htc_cols = [c for c in heater_df.columns if c.startswith("HTC_")]
    outlet_cols = [c for c in heater_df.columns if c.startswith("OUTLET_TEMP_")]
    u2_cols = [c for c in heater_df.columns if c.startswith("U2_")]

    print("Dataset summary:")
    print(f" - Heater rows: {len(heater_df)}")
    print(f" - Acid rows: {len(acid_df)}")
    print(f" - HTC columns: {len(htc_cols)}")
    print(f" - Outlet columns: {len(outlet_cols)}")
    print(f" - U2 columns: {len(u2_cols)}")


def _archive_generated_outputs() -> tuple[Path | None, int]:
    sources = [DATA_PROCESSED_DIR, PLOTS_DIR]
    moves: list[tuple[Path, Path]] = []
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_root = TRASH_DIR / timestamp
    for source_dir in sources:
        if not source_dir.exists():
            continue
        for item in sorted(source_dir.iterdir()):
            if item.name in {".gitkeep", ".plot_cache"}:
                continue
            subdir = "processed" if source_dir == DATA_PROCESSED_DIR else "plots"
            moves.append((item, archive_root / subdir / item.name))

    if not moves:
        return None, 0

    for src, dst in moves:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
    return archive_root, len(moves)


def _plot_u2_per_heater() -> list[Path]:
    _safe_plot_backend()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heater_df = dstruct.HEATER_DF
    if "Time" not in heater_df.columns:
        return []

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    col_map = dstruct.HEAT_EXCHANGER_COLUMN_MAP
    u2_cols = [c for c in heater_df.columns if c.startswith("U2_")]

    paths: list[Path] = []
    for col in u2_cols:
        series = heater_df[col]
        if series.notna().sum() == 0:
            continue
        label = col_map.get(col, col)
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(heater_df["Time"], series, linewidth=1.4, color="#1f77b4")
        ax.set_title(label)
        ax.set_xlabel("Time")
        ax.set_ylabel("U2 pump flow")
        ax.grid(alpha=0.3)
        out = PLOTS_DIR / f"u2_daily_{_safe_name(col)}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        paths.append(out)
    return paths


def _plot_train_overview_means() -> list[Path]:
    _safe_plot_backend()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heater_df = dstruct.HEATER_DF
    if "Time" not in heater_df.columns:
        return []

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for train in "ABCD":
        htc_cols = [c for c in heater_df.columns if c.startswith("HTC_") and c.endswith(train)]
        out_cols = [c for c in heater_df.columns if c.startswith("OUTLET_TEMP_") and c.endswith(train)]
        u2_cols = [c for c in heater_df.columns if c.startswith("U2_")]
        if not htc_cols and not out_cols and not u2_cols:
            continue

        fig, ax = plt.subplots(figsize=(12, 4))
        if htc_cols:
            ax.plot(heater_df["Time"], heater_df[htc_cols].mean(axis=1, skipna=True), linewidth=1.4, label="HTC mean")
        if out_cols:
            ax.plot(
                heater_df["Time"],
                heater_df[out_cols].mean(axis=1, skipna=True),
                linewidth=1.4,
                label="Outlet Temp mean",
            )
        if u2_cols:
            ax.plot(heater_df["Time"], heater_df[u2_cols].mean(axis=1, skipna=True), linewidth=1.4, label="U2 mean")
        ax.set_title(f"Train {train} Overview (Heaters 11-19)")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        out = PLOTS_DIR / f"train_{train}_overview_means.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        paths.append(out)
    return paths


def _plot_htc_pressure_by_train() -> list[Path]:
    _safe_plot_backend()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heater_df = dstruct.HEATER_DF
    if "Time" not in heater_df.columns:
        return []

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    col_map = dstruct.HEAT_EXCHANGER_COLUMN_MAP
    paths: list[Path] = []

    def heater_num(col: str) -> int:
        # HTC_11A -> 11
        return int(col.split("_")[1][:-1])

    panel_specs: list[tuple[str, str, list[str]]] = []
    for train in "ABCD":
        train_cols = [c for c in heater_df.columns if c.startswith("HTC_") and c.endswith(train)]
        lp_cols = [c for c in train_cols if 11 <= heater_num(c) <= 15]
        hp_cols = [c for c in train_cols if 16 <= heater_num(c) <= 19]

        for pressure, cols in [("LP", lp_cols), ("HP", hp_cols)]:
            if not cols:
                continue
            non_null_total = int(heater_df[cols].notna().sum().sum())
            if non_null_total == 0:
                continue
            panel_specs.append((train, pressure, cols))

    if not panel_specs:
        return paths

    # All train/pressure panels in one figure (expected 7 panels).
    fig, axes = plt.subplots(4, 2, figsize=(18, 16), sharex=True)
    flat_axes = axes.ravel()
    time_s = pd.to_datetime(heater_df["Time"])

    for idx, (train, pressure, cols) in enumerate(panel_specs):
        ax = flat_axes[idx]
        for col in cols:
            label = col_map.get(col, col)
            y = pd.to_numeric(heater_df[col], errors="coerce")
            ax.plot(time_s, y, linewidth=1.0, label=label)
        ax.set_title(f"Train {train} {pressure} HTC (Cleaned)")
        ax.set_ylabel("HTC")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", ncols=2, fontsize=7)

    for idx in range(len(panel_specs), len(flat_axes)):
        flat_axes[idx].axis("off")

    for ax in flat_axes[-2:]:
        if ax.has_data():
            ax.set_xlabel("Time")

    out = PLOTS_DIR / "htc_pressure_all_in_one.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    paths.append(out)

    return paths


def main() -> None:
    print("Alumina Process Optimisation - Project Entry Point")
    print(f"Raw data directory: {DATA_RAW_DIR}")
    print(f"Processed data directory: {DATA_PROCESSED_DIR}")
    print(f"Raw data search order: {PROJECT_ROOT / 'rawdata'}, {DATA_RAW_DIR}")
    archive_root, archived_count = _archive_generated_outputs()
    if archive_root is not None:
        print(f"Archived {archived_count} generated items to: {archive_root}")
    else:
        print("No legacy generated outputs needed archiving.")

    result = cdata.run_default_pipeline(
        filename="HTC Data VALUES.xlsx",
        acid_filename="Acid Shot History_2022_backup.xlsm",
        u2_filename="U2_1day_average (1).xlsx",
        iqr_multiplier=1.5,
        output_filename="heater_wide_records.json",
        output_bundle_filename="cleaned_data.json",
        max_removed_fraction=0.35,
    )
    print(f"Input file: {result['filename']}")
    print("Extracted sheets: HTC, Outlet Temperature")
    print(f"Heaters requested (11-19 x A-D): {result['heater_slots']}")
    print(f"Rows before filtering: {result['rows_before']}")
    print(f"Rows kept: {result['rows_kept']}")
    print(f"HTC values changed by regime-Hampel: {result['htc_removed_values']}")
    print(f"Outlet values changed by regime-Hampel: {result['outlet_removed_values']}")
    print(f"U2 pump-flow values changed by regime-Hampel: {result['u2_removed_values']}")
    print(f"Heater smoothing guard pass: {result['heater_smoothing_guard']['pass']}")
    print(f"U2 smoothing guard pass: {result['u2_smoothing_guard']['pass']}")
    print("Train operating windows (Outlet Temperature):")
    for train, meta in result["train_regimes"].items():
        print(
            f" - Train {train}: windows={meta['windows']}, "
            f"removed_htc={meta['htc_removed_values']}, "
            f"removed_outlet={meta['outlet_removed_values']}, "
            f"removed_u2={meta['u2_removed_values']}, "
            f"threshold={meta['threshold']:.2f}"
        )
    print(f"Wrote heater JSON: {result['json_path'].name}")
    print(f"Wrote U2 pump-flow JSON: {result['u2_json_path'].name}")
    print(f"Acid rows before filtering: {result['acid_rows_before']}")
    print(f"Acid rows kept: {result['acid_rows_kept']}")
    print(f"Acid rows in Unit 2 heater scope (11-19): {result['acid_unit2_rows']}")
    print(f"Acid values changed by robust filter: {result['acid_removed_values']}")
    print(f"Acid smoothing guard pass: {result['acid_smoothing_guard']['pass']}")
    print(f"Wrote acid JSON: {result['acid_json_path'].name}")
    print(f"Wrote heater-wide JSON: {result['json_path'].name}")
    print(f"Wrote heater-frame JSON: {result['heater_frame_json_path'].name}")
    print(f"Wrote heater-grouped JSON: {result['heater_grouped_json_path'].name}")
    print(f"Wrote plant daily JSON: {result['plant_daily_json_path'].name}")
    print(f"Wrote Unit 2 acid JSON: {result['acid_unit2_json_path'].name}")
    print(f"Wrote unified JSON bundle: {result['bundle_json_path'].name}")
    print(
        "Wrote regime analysis outputs: "
        f"{result['regime_analysis_json_path'].name}, {result['regime_analysis_csv_path'].name}"
    )

    dstruct.load_global_data_structs(result["bundle_json_path"].name)
    print("Loaded global data structs from cleaned_data.json")
    print(f"Global exchanger dictionary size: {len(dstruct.HEAT_EXCHANGER_NAME_MAP)}")
    print(f"Example mapping: 11A -> {dstruct.HEAT_EXCHANGER_NAME_MAP.get('11A')}")
    print(f"Global heater dataframe rows: {len(dstruct.HEATER_DF)}")
    print(f"Global heater-frame rows: {len(dstruct.HEATER_FRAME_DF)}")
    print(f"Global acid dataframe rows: {len(dstruct.ACID_SHOT_DF)}")
    print(f"Global process-daily rows: {len(dstruct.PROCESS_DAILY_DF)}")
    print("Train-separated global dataframe rows:")
    for train in sorted(dstruct.HEATER_DF_BY_TRAIN):
        print(f" - Train {train}: {len(dstruct.HEATER_DF_BY_TRAIN[train])} rows")
    print(f"Heater-grouped payloads: {len(dstruct.HEATER_FRAMES_BY_HEATER)}")
    _print_dataset_summary()
    regime_analysis = dstruct.ANALYSIS.get("heater_regime_decay", {})
    if regime_analysis:
        print(
            "Operating regime rows: "
            f"{regime_analysis['summary']['operating_regime_count']} train windows, "
            f"{regime_analysis['summary']['operating_heater_regime_metric_count']} heater windows"
        )
    print("Active plot generation is disabled; legacy plot files were archived to trash.")


if __name__ == "__main__":
    main()
