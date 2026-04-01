from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FILE_PATH = Path("rawdata") / "HTC Data VALUES (1).xlsx"
REQUESTED_SHEET = "HTC data values (1)"
FALLBACK_SHEET = "HTC"


def resolve_sheet_name(excel_path: Path) -> str:
	"""Return the requested sheet if available, otherwise fall back to HTC."""
	workbook = pd.ExcelFile(excel_path)
	if REQUESTED_SHEET in workbook.sheet_names:
		return REQUESTED_SHEET
	if FALLBACK_SHEET in workbook.sheet_names:
		print(
			f"Sheet '{REQUESTED_SHEET}' not found. "
			f"Using '{FALLBACK_SHEET}' instead."
		)
		return FALLBACK_SHEET
	raise ValueError(
		f"Neither '{REQUESTED_SHEET}' nor '{FALLBACK_SHEET}' exists in {excel_path}. "
		f"Available sheets: {workbook.sheet_names}"
	)


def load_and_clean_htc_data(excel_path: Path, sheet_name: str) -> tuple[pd.Series, np.ndarray, list[str]]:
	# Header row 3 contains Date + short HTC tag names (e.g., 6A, 7A, ...).
	raw = pd.read_excel(excel_path, sheet_name=sheet_name, header=2)
	raw = raw.rename(columns={raw.columns[1]: "Date"})

	date_series = pd.to_datetime(raw["Date"], errors="coerce")
	htc_values = raw.iloc[:, 2:].replace(r"^\s*\[.*\].*$", np.nan, regex=True)
	htc_values = htc_values.apply(pd.to_numeric, errors="coerce")

	matrix = htc_values.to_numpy(dtype=float)
	sensor_names = htc_values.columns.astype(str).tolist()

	valid_rows = (~date_series.isna()) & (~np.isnan(matrix).all(axis=1))
	return date_series[valid_rows], matrix[valid_rows], sensor_names


def main() -> None:
	sheet = resolve_sheet_name(FILE_PATH)
	dates, htc_matrix, sensor_names = load_and_clean_htc_data(FILE_PATH, sheet)

	mean_htc = np.nanmean(htc_matrix, axis=1)
	min_htc = np.nanmin(htc_matrix, axis=1)
	max_htc = np.nanmax(htc_matrix, axis=1)

	print(f"Data shape after cleaning: {htc_matrix.shape}")
	print(f"First sensor tags: {sensor_names[:10]}")

	plt.figure(figsize=(12, 6))
	plt.plot(dates, mean_htc, color="tab:blue", linewidth=2, label="Average HTC (all sensors)")
	plt.fill_between(dates, min_htc, max_htc, color="tab:blue", alpha=0.2, label="Min-Max range")
	plt.title("HTC Trends from HTC Data VALUES (1)")
	plt.xlabel("Date")
	plt.ylabel("HTC")
	plt.grid(alpha=0.3)
	plt.legend()
	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()