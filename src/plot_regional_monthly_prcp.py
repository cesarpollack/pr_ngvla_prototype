#!/usr/bin/env python3
"""
plot_regional_monthly_prcp.py

Line charts of monthly precipitation for representative climate
regions in Puerto Rico, using daily_prcp_pr.csv (2020).

Style is matched to plot_regional_monthly_temps.py.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # render to file only (no GUI required)

from pathlib import Path
from typing import Dict, List

import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# 1. Input parameters
# -------------------------------------------------------------------

# Path to the CSV containing daily precipitation values
# ➜ Adjust ONLY if your file lives somewhere else.
DATA_CSV = Path("data") / "processed" / "daily_prcp_pr.csv"
# If the file is next to this script, you could use:
# DATA_CSV = Path(__file__).resolve().parent / "daily_prcp_pr.csv"

# Year to analyze
TARGET_YEAR = 2020

# Mapping: region name → station ID + short label for the plot legend
# (same stations as in the temperature script) - We switch to Adjuntas because Aibonito station is empty
REPRESENTATIVE_STATIONS: Dict[str, Dict[str, str]] = {
    "Interior mountains – Adjuntas (Cordillera Central)": {
        "station_id": "GHCND:RQC00660061",  # <-- REPLACE with the real ID you found
        "short_label": "Adjuntas (Interior)",
    },
    "Dry south coast – Guayama": {
        "station_id": "GHCND:RQC00664193",  # GUAYAMA 1 SW
        "short_label": "Guayama (S Coast)",
    },
    "Humid east – Roosevelt Roads": {
        "station_id": "GHCND:RQW00011630",  # ROOSEVELT ROADS
        "short_label": "Roosevelt Rds (E)",
    },
    "Humid north coast – Vega Baja": {
        "station_id": "GHCND:RQC00666730",  # PALMAREJO VEGA BAJA
        "short_label": "Vega Baja (N Coast)",
    },
    "West / Southwest – Coloso": {
        "station_id": "GHCND:RQC00662801",  # COLOSO
        "short_label": "Coloso (West)",
    },
}


# Name of the daily precipitation column (in millimetres)
PRCP_COLUMN = "prcp_mm"


# -------------------------------------------------------------------
# 2. Functions: loading + preprocessing
# -------------------------------------------------------------------

def load_daily_precipitation_data(csv_path: Path) -> pd.DataFrame:
    """
    Load the CSV containing daily precipitation and add useful datetime columns.

    Returns a DataFrame with (at least):
    ['station', 'name', 'lat', 'lon', 'date', 'year', 'month', 'prcp_mm']
    """
    print(f"[INFO] Reading data from: {csv_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded {len(df)} rows. Columns: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    return df


def compute_monthly_total_by_station(
    df: pd.DataFrame,
    year: int,
    prcp_col: str = PRCP_COLUMN,
) -> pd.DataFrame:
    """
    Compute the monthly TOTAL precipitation for each station for a specified year.

    Returns:
        ['station', 'name', 'lat', 'lon', 'month', 'prcp_mm_monthly']
    """
    df_year = df[df["year"] == year].copy()
    print(f"[INFO] Rows for year {year}: {len(df_year)}")

    if df_year.empty:
        raise ValueError(f"No data found for year {year}")

    if prcp_col not in df_year.columns:
        raise ValueError(
            f"Column {prcp_col!r} not found. Available: {df_year.columns.tolist()}"
        )

    grouped = (
        df_year.groupby(["station", "name", "lat", "lon", "month"], as_index=False)[
            prcp_col
        ].sum()
    )

    monthly_df = grouped.rename(columns={prcp_col: "prcp_mm_monthly"})
    print(f"[INFO] Monthly table shape: {monthly_df.shape}")

    return monthly_df


# -------------------------------------------------------------------
# 3. Filter the representative stations
# -------------------------------------------------------------------

def subset_representative_stations(
    monthly_df: pd.DataFrame,
    station_config: Dict[str, Dict[str, str]],
) -> pd.DataFrame:
    """
    Keep only the stations defined in REPRESENTATIVE_STATIONS, and
    add region labels for plotting.
    """
    wanted_ids: List[str] = [cfg["station_id"] for cfg in station_config.values()]
    rep_df = monthly_df[monthly_df["station"].isin(wanted_ids)].copy()

    # --- DIAGNOSTIC BLOCK ---
    print("\n[DEBUG] Representative stations coverage:")
    for region_name, cfg in station_config.items():
        sid = cfg["station_id"]
        n_rows = (monthly_df["station"] == sid).sum()
        print(f"  {region_name} ({sid}): {n_rows} monthly rows in {TARGET_YEAR}")
    print()
    # -------------------------    

    inv_map: Dict[str, Dict[str, str]] = {
        cfg["station_id"]: {
            "region": region_name,
            "region_label": cfg["short_label"],
        }
        for region_name, cfg in station_config.items()
    }

    rep_df["region"] = rep_df["station"].apply(
        lambda x: inv_map.get(x, {}).get("region", "Unknown region")
    )
    rep_df["region_label"] = rep_df["station"].apply(
        lambda x: inv_map.get(x, {}).get("region_label", "Unknown")
    )

    print(f"[INFO] Representative rows: {len(rep_df)}")
    return rep_df


# -------------------------------------------------------------------
# 4. Plotting
# -------------------------------------------------------------------

def plot_monthly_precipitation_lines(
    rep_df: pd.DataFrame,
    year: int,
    output_path: Path | None = None,
) -> None:
    """
    Plot line charts of monthly precipitation for each representative region.

    X-axis → month
    Y-axis → monthly precipitation (mm)
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    months = range(1, 13)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for region_name in sorted(rep_df["region"].unique()):
        df_region = rep_df[rep_df["region"] == region_name].sort_values("month")
        label = df_region["region_label"].iloc[0]

        ax.plot(
            df_region["month"],
            df_region["prcp_mm_monthly"],
            marker="o",
            linewidth=2.0,
            label=label,
        )

    ax.set_xticks(list(months))
    ax.set_xticklabels(month_labels)

    ax.set_xlabel("Month")
    ax.set_ylabel("Monthly precipitation (mm)")
    ax.set_title(f"Regional Monthly Precipitation – Puerto Rico ({year})")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Representative Regions", loc="best")

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
        print(f"[INFO] Saved figure to: {output_path.resolve()}")


# -------------------------------------------------------------------
# 5. Main
# -------------------------------------------------------------------

def main() -> None:
    df_daily = load_daily_precipitation_data(DATA_CSV)
    df_monthly = compute_monthly_total_by_station(df_daily, year=TARGET_YEAR)
    df_rep = subset_representative_stations(df_monthly, station_config=REPRESENTATIVE_STATIONS)

    output_file = Path("outputs") / "maps" / "fig_regional_monthly_prcp_2020.png"
    plot_monthly_precipitation_lines(df_rep, year=TARGET_YEAR, output_path=output_file)


if __name__ == "__main__":
    main()
