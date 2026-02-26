#!/usr/bin/env python3
"""
plot_regional_monthly_temps.py

Line charts of monthly mean temperature for representative climate
regions in Puerto Rico, using daily_temps_pr.csv.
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

# Path to the CSV containing daily temperature values
# Adjust according to your folder structure.
DATA_CSV = Path("data") / "processed" / "daily_temps_pr.csv"
# If the file is next to this script, you can use:
# DATA_CSV = Path("daily_temps_pr.csv")

# Year to analyze (for your prototype this is 2020)
TARGET_YEAR = 2020

# Mapping: region name → station ID + short label for the plot legend
# These stations were selected because:
#   - They represent different climatic regions of Puerto Rico
#   - They have good data coverage for 2020
REPRESENTATIVE_STATIONS: Dict[str, Dict[str, str]] = {
    "Interior mountains – Aibonito (Cordillera Central)": {
        "station_id": "GHCND:RQC00660158",  # AIBONITO 1 S
        "short_label": "Aibonito (Interior)",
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

# Which temperature variable to plot?
# Options:
#   - "tavg_c": daily mean temperature
#   - "tmin_c": daily minimum temperature
#   - "tmax_c": daily maximum temperature
TEMP_COLUMN = "tavg_c"


# -------------------------------------------------------------------
# 2. Functions: loading + preprocessing
# -------------------------------------------------------------------

def load_daily_temperature_data(csv_path: Path) -> pd.DataFrame:
    """
    Load the CSV containing daily temperatures and add useful datetime columns.

    This function:
        - Reads the CSV
        - Converts 'date' into a datetime type
        - Adds 'year' and 'month' columns
        - Returns a clean DataFrame ready for aggregation

    Parameters
    ----------
    csv_path : Path
        Path to daily_temps_pr.csv

    Returns
    -------
    df : pd.DataFrame
        DataFrame columns include:
        ['station', 'name', 'lat', 'lon', 'date', 'year', 'month',
         'tmin_c', 'tmax_c', 'tavg_c']
    """
    df = pd.read_csv(csv_path)

    # Convert date strings to pandas datetime objects
    df["date"] = pd.to_datetime(df["date"])

    # Extract year and month as numeric columns
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    return df


def compute_monthly_mean_by_station(
    df: pd.DataFrame,
    year: int,
    temp_col: str = "tavg_c",
) -> pd.DataFrame:
    """
    Compute the monthly mean temperature for each station for a specified year.

    Parameters
    ----------
    df : pd.DataFrame
        Output from load_daily_temperature_data()
    year : int
        Year to analyze (e.g., 2020)
    temp_col : str
        Which temperature variable to average ('tavg_c', 'tmin_c', or 'tmax_c')

    Returns
    -------
    monthly_df : pd.DataFrame
        Contains:
        ['station', 'name', 'lat', 'lon', 'month', 'temp_c_monthly']
    """
    # Filter only the rows belonging to the selected year
    df_year = df[df["year"] == year].copy()

    if df_year.empty:
        raise ValueError(f"No data found for year {year}")

    if temp_col not in df_year.columns:
        raise ValueError(
            f"Temperature column {temp_col!r} not found in dataset. "
            f"Available columns: {df_year.columns.tolist()}"
        )

    # Group by station and month and compute the monthly mean
    grouped = (
        df_year.groupby(
            ["station", "name", "lat", "lon", "month"],
            as_index=False
        )[temp_col].mean()
    )

    # Rename the output column to something clearer
    monthly_df = grouped.rename(columns={temp_col: "temp_c_monthly"})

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

    Parameters
    ----------
    monthly_df : pd.DataFrame
        Output of compute_monthly_mean_by_station()
    station_config : dict
        Dictionary of representative stations

    Returns
    -------
    rep_df : pd.DataFrame
        Contains the added columns:
            - 'region'
            - 'region_label'
    """
    wanted_ids: List[str] = [
        cfg["station_id"] for cfg in station_config.values()
    ]

    rep_df = monthly_df[monthly_df["station"].isin(wanted_ids)].copy()

    # Build lookup: station_id → region + label
    inv_map: Dict[str, Dict[str, str]] = {
        cfg["station_id"]: {
            "region": region_name,
            "region_label": cfg["short_label"],
        }
        for region_name, cfg in station_config.items()
    }

    # Fill new columns
    rep_df["region"] = rep_df["station"].apply(
        lambda x: inv_map.get(x, {}).get("region", "Unknown region")
    )
    rep_df["region_label"] = rep_df["station"].apply(
        lambda x: inv_map.get(x, {}).get("region_label", "Unknown")
    )

    return rep_df


# -------------------------------------------------------------------
# 4. Plotting function
# -------------------------------------------------------------------

def plot_monthly_temperature_lines(
    rep_df: pd.DataFrame,
    year: int,
    output_path: Path | None = None,
) -> None:
    """
    Plot line charts of monthly mean temperature for each representative region.

    X-axis → months (1–12)
    Y-axis → monthly mean temperature (°C)
    Each line → one representative region

    Parameters
    ----------
    rep_df : pd.DataFrame
        Output from subset_representative_stations()
    year : int
        Year shown in the plot title
    output_path : Path or None
        If provided, the figure will be saved to that path
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    months = range(1, 13)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    # Plot one line for each region
    for region_name in sorted(rep_df["region"].unique()):
        df_region = (
            rep_df[rep_df["region"] == region_name]
            .sort_values("month")
        )

        label = df_region["region_label"].iloc[0]

        ax.plot(
            df_region["month"],
            df_region["temp_c_monthly"],
            marker="o",
            linewidth=2.0,
            label=label,
        )

    ax.set_xticks(list(months))
    ax.set_xticklabels(month_labels)

    ax.set_xlabel("Month")
    ax.set_ylabel("Mean monthly temperature (°C)")
    ax.set_title(f"Regional Monthly Mean Temperature – Puerto Rico ({year})")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Representative Regions", loc="best")

    fig.tight_layout()

    # Save to file only (no GUI)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
        print(f"Saved figure to: {output_path.resolve()}")
    # No plt.show() here (headless mode)


# -------------------------------------------------------------------
# 5. Main script entry point
# -------------------------------------------------------------------

def main() -> None:
    """Main function executed when running this script from the command line."""
    df_daily = load_daily_temperature_data(DATA_CSV)

    df_monthly = compute_monthly_mean_by_station(
        df_daily,
        year=TARGET_YEAR,
        temp_col=TEMP_COLUMN,
    )

    df_rep = subset_representative_stations(
        df_monthly,
        station_config=REPRESENTATIVE_STATIONS,
    )

    # Save inside outputs/maps/
    output_file = Path("outputs") / "maps" / "fig_regional_monthly_tavg_2020.png"

    plot_monthly_temperature_lines(
        df_rep,
        year=TARGET_YEAR,
        output_path=output_file,
    )


if __name__ == "__main__":
    main()
