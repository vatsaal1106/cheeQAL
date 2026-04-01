"""Plot all heater variables from U2_1day_average dataset."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import os

# Add parent dir so we can import sibling package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataanalysis.datacleaning import read_heater_data

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "raw", "U2_1day_average (1).xlsx",
)
OUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "processed", "heater_overview.png",
)

df = read_heater_data(DATA_PATH)

ttpv_cols = [c for c in df.columns if c.startswith("D2H") and c.endswith(":TTPV")]
htc_cols = [c for c in df.columns if c.endswith(":GX.HTC")]
ft_pressure_cols = sorted(c for c in df.columns if c.startswith("D2FT") and ":PTPV" in c)
ft_level_cols = sorted(
    c for c in df.columns
    if c.startswith("D2FT") and any(c.endswith(s) for s in (":LTPV", ":LCPV", ":LcPV"))
)
trains = ["A", "B", "C", "D"]

fig, axes = plt.subplots(4, 3, figsize=(28, 22), sharex=True)
fig.suptitle("Heater Data — U2 1-Day Average", fontsize=16, y=0.98)

for i, train in enumerate(trains):
    # --- Outlet temperature ---
    cols = sorted(c for c in ttpv_cols if c.split(":")[0].endswith(train))
    ax = axes[i, 0]
    for col in cols:
        label = col.split(":")[0].replace("D2H", "H")
        ax.plot(df["Time"], df[col], label=label, linewidth=0.8)
    ax.set_ylabel("Outlet Temp (°C)")
    ax.set_title(f"Train {train} — Outlet Temperature (TTPV)")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.grid(True, alpha=0.3)

    # --- Heat-transfer coefficient ---
    cols = sorted(c for c in htc_cols if c.split(":")[0].endswith(train))
    ax = axes[i, 1]
    for col in cols:
        label = col.split(":")[0].replace("D2H", "H")
        ax.plot(df["Time"], df[col], label=label, linewidth=0.8)
    ax.set_ylabel("HTC (W/m²K)")
    ax.set_title(f"Train {train} — Heat Transfer Coefficient (HTC)")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    ax.grid(True, alpha=0.3)

    # --- Flash tank pressure (shared across trains) ---
    ax = axes[i, 2]
    if i == 0:
        # Plot pressure on first row
        for col in ft_pressure_cols:
            label = col.replace("D2FT", "FT").split(":")[0]
            ax.plot(df["Time"], df[col], label=label, linewidth=0.8)
        ax.set_ylabel("Pressure (kPa)")
        ax.set_title("Flash Tank Pressure (PTPV)")
        ax.legend(fontsize=7, ncol=3, loc="upper right")
        ax.grid(True, alpha=0.3)
    elif i == 1:
        # Plot level on second row
        for col in ft_level_cols:
            label = col.replace("D2FT", "FT").replace("levmed", "").split(":")[0]
            ax.plot(df["Time"], df[col], label=label, linewidth=0.8)
        ax.set_ylabel("Level (%)")
        ax.set_title("Flash Tank Level")
        ax.legend(fontsize=7, ncol=3, loc="upper right")
        ax.grid(True, alpha=0.3)
    else:
        ax.set_visible(False)

axes[-1, 0].set_xlabel("Date")
axes[-1, 1].set_xlabel("Date")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved → {OUT_PATH}")
