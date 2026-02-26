#!/usr/bin/env python3
"""
plot_regional_monthly_wind_era5.py

Create line charts of monthly mean 10 m wind speed for
representative climate regions in Puerto Rico, using
ERA5-Land *daily* 10 m wind (u10, v10) stored in monthly ZIPs.

The plotting style is intentionally similar to
plot_regional_monthly_temps.py so both figures can be used
side by side in your poster.

Workflow (conceptual)
---------------------
1. For each month (Jan–Dec) of TARGET_YEAR:
   - Unzip the corresponding ERA5-Land daily ZIP file.
   - Open the NetCDF(s) inside (containing u10 and v10).
   - Ensure we have a 'time' coordinate.
   - Compute daily 10 m wind speed:
         wind10m = sqrt(u10**2 + v10**2)
   - For each representative region (station):
       * Take the nearest grid point to the station coordinates.
       * Average wind10m over all days of that month.
   - Store these monthly means in a tidy table.

2. After looping over all months, plot:
   - x-axis: Month (Jan–Dec)
   - y-axis: Mean monthly 10 m wind speed (m/s)
   - One line per representative region.

Inputs
------
- ERA5-Land daily wind ZIPs:
    data/raw/era5_land/daily_wind/
      era5_land_daily_wind10m_pr_2020_01.zip
      ...
      era5_land_daily_wind10m_pr_2020_12.zip

  Each ZIP is expected to contain one or more NetCDF files
  with variables u10 and v10 (10 m zonal and meridional wind).

- daily_temps_pr.csv (used only to get station coordinates):
    data/processed/daily_temps_pr.csv

Outputs
-------
- Figure (PNG):
    outputs/maps/fig_regional_monthly_wind10m_era5_2020.png
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # render to file only, no GUI

from pathlib import Path
from typing import Dict, List
import tempfile
import zipfile

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt


# -------------------------------------------------------------------
# 1. Configuration
# -------------------------------------------------------------------

# Year to analyze
TARGET_YEAR = 2020

# Directory where the monthly ZIPs live
ERA5_DAILY_ZIP_DIR = Path("data") / "raw" / "era5_land" / "daily_wind"

# Name pattern for each ZIP
# Example for January 2020:
#   data/raw/era5_land/daily_wind/era5_land_daily_wind10m_pr_2020_01.zip
ERA5_ZIP_TEMPLATE = "era5_land_daily_wind10m_pr_{year}_{month:02d}.zip"

# CSV used only to get station coordinates (lat, lon)
TEMPS_CSV_FOR_COORDS = Path("data") / "processed" / "daily_temps_pr.csv"

# Mapping: region name → station ID + short legend label
REPRESENTATIVE_STATIONS: Dict[str, Dict[str, str]] = {
    "South Coast (Dry Region)": {
        "station_id": "GHCND:RQC00664193",        # Guayama 1 SW
        "short_label": "Guayama (S Coast)",
    },
    "East Coast (Trade-Wind Region)": {
        "station_id": "GHCND:RQW00011630",        # Roosevelt Roads
        "short_label": "Roosevelt Rds (E)",
    },
    "North Coast (Humid Atlantic Region)": {
        "station_id": "GHCND:RQC00666730",        # Vega Baja (N Coast)
        "short_label": "Vega Baja (N Coast)",
    },
    "Interior Mountains (High-Elevation Region)": {
        "station_id": "GHCND:RQC00660158",        # Aibonito 1 S
        "short_label": "Aibonito (Interior)",
    },
    "West Region (Intermediate / Transitional)": {
        "station_id": "GHCND:RQC00662801",        # Coloso
        "short_label": "Coloso (West)",
    },
}

# Where to save the final figure
OUT_FIG = Path("outputs") / "maps" / "fig_regional_monthly_wind10m_era5_2020.png"


# -------------------------------------------------------------------
# 2. Station coordinate helper
# -------------------------------------------------------------------

def load_station_coordinates(csv_path: Path,
                             station_ids: List[str]) -> pd.DataFrame:
    """
    Load station latitude/longitude from daily_temps_pr.csv.

    We use this CSV only to get station metadata (lat, lon) for
    the requested GHCND station IDs.

    Parameters
    ----------
    csv_path : Path
        Path to daily_temps_pr.csv (or equivalent).
    station_ids : list of str
        List of GHCND station IDs of interest.

    Returns
    -------
    coords_df : pd.DataFrame
        Columns: ['station', 'lat', 'lon']
        One row per requested station.
    """
    usecols = ["station", "lat", "lon"]
    df = pd.read_csv(csv_path, usecols=usecols)

    # Unique station metadata (lat, lon do not change in the file)
    df_unique = df.drop_duplicates(subset=["station"])

    coords_df = df_unique[df_unique["station"].isin(station_ids)].copy()

    if len(coords_df) != len(station_ids):
        missing = sorted(set(station_ids) - set(coords_df["station"]))
        raise ValueError(
            f"Some station IDs were not found in {csv_path}:\n"
            f"  Missing: {missing}"
        )

    return coords_df


# -------------------------------------------------------------------
# 3. ERA5-Land monthly wind helper
# -------------------------------------------------------------------

def open_era5_month_wind_from_zip(zip_path: Path) -> xr.DataArray:
    """
    Open a single ERA5-Land monthly ZIP and return a DataArray with
    daily 10 m wind speed:

        wind10m(time, lat, lon) in m/s.
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    # 1) Extract ZIP into a temporary directory
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir_path)

        # 2) Open all NetCDF files inside the temp directory
        nc_files = sorted(tmpdir_path.glob("*.nc"))
        if not nc_files:
            raise FileNotFoundError(
                f"No .nc files found inside extracted ZIP: {zip_path}"
            )

        ds = xr.open_mfdataset(nc_files, combine="by_coords")

        # 3) Ensure we have a 'time' coordinate
        if "time" not in ds.coords:
            if "valid_time" in ds.coords:
                ds = ds.rename({"valid_time": "time"})
            else:
                raise KeyError(
                    f"No 'time' or 'valid_time' coordinate found in {zip_path}.\n"
                    f"Available coords: {list(ds.coords)}"
                )

        # 4) Compute wind speed from u10 and v10
        if ("u10" not in ds.data_vars) or ("v10" not in ds.data_vars):
            raise KeyError(
                f"Variables 'u10' and/or 'v10' not found in NetCDF files for {zip_path}.\n"
                f"Available variables: {list(ds.data_vars)}"
            )

        u10 = ds["u10"]
        v10 = ds["v10"]

        wind_speed = np.sqrt(u10 ** 2 + v10 ** 2)
        wind_speed.name = "wind10m"

        # --- NEW PART: normalize coordinate names before transpose ---
        # ERA5-Land often uses 'latitude' and 'longitude' as dimension names.
        rename_dims = {}
        if "latitude" in wind_speed.dims:
            rename_dims["latitude"] = "lat"
        if "longitude" in wind_speed.dims:
            rename_dims["longitude"] = "lon"
        if rename_dims:
            wind_speed = wind_speed.rename(rename_dims)
        # -------------------------------------------------------------

        # Ensure canonical dimension order (time, lat, lon)
        wind_speed = wind_speed.transpose("time", "lat", "lon")

        return wind_speed



# -------------------------------------------------------------------
# 4. Compute monthly mean wind at the representative stations
# -------------------------------------------------------------------

def compute_monthly_wind_at_stations(
    year: int,
    station_config: Dict[str, Dict[str, str]],
    station_coords: pd.DataFrame,
) -> pd.DataFrame:
    """
    For each month of a given year, and for each representative station:
      - Open the corresponding ERA5-Land daily wind ZIP.
      - Compute daily wind speed fields.
      - Sample at the nearest grid point to the station.
      - Average over the days in that month.

    Returns a tidy DataFrame ready for plotting.

    Parameters
    ----------
    year : int
        Target year (e.g. 2020).
    station_config : dict
        Mapping from region name to station metadata.
    station_coords : pd.DataFrame
        Coordinates table returned by load_station_coordinates().

    Returns
    -------
    df_out : pd.DataFrame
        Columns:
            - 'region_name'        (full descriptive region name)
            - 'region_label'       (short label for legend)
            - 'station_id'
            - 'month'              (1–12)
            - 'wind_ms_monthly'    (mean 10 m wind speed for that month)
    """
    records = []

    # Quick lookup: station_id -> (lat, lon)
    coord_map = {
        row["station"]: (row["lat"], row["lon"])
        for _, row in station_coords.iterrows()
    }

    # Loop over calendar months
    for month in range(1, 13):
        zip_name = ERA5_ZIP_TEMPLATE.format(year=year, month=month)
        zip_path = ERA5_DAILY_ZIP_DIR / zip_name

        print(f"[INFO] Processing ERA5-Land wind for {year}-{month:02d} ...")
        wind_month = open_era5_month_wind_from_zip(zip_path)  # (time, lat, lon)

        # For each region / station, compute monthly mean at the nearest grid cell
        for region_name, cfg in station_config.items():
            station_id = cfg["station_id"]
            short_label = cfg["short_label"]

            lat0, lon0 = coord_map[station_id]

            # Select nearest grid point
            wind_station = wind_month.sel(
                lat=lat0,
                lon=lon0,
                method="nearest",
            )

            # Mean over all days in this month
            monthly_mean = float(wind_station.mean(dim="time", skipna=True).values)

            records.append(
                {
                    "region_name": region_name,
                    "region_label": short_label,
                    "station_id": station_id,
                    "month": month,
                    "wind_ms_monthly": monthly_mean,
                }
            )

    df_out = pd.DataFrame.from_records(records)
    return df_out


# -------------------------------------------------------------------
# 5. Plotting function (same style as temperature figure)
# -------------------------------------------------------------------

def plot_monthly_wind_lines(
    df: pd.DataFrame,
    year: int,
    output_path: Path | None = None,
) -> None:
    """
    Plot line charts of monthly mean 10 m wind speed for each
    representative region.

    Parameters
    ----------
    df : pd.DataFrame
        Output from compute_monthly_wind_at_stations().
    year : int
        Year used in the plot title.
    output_path : Path or None
        If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    months = list(range(1, 13))
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    # Plot one line per region (sorted to have deterministic color order)
    for region_name in sorted(df["region_name"].unique()):
        df_region = df[df["region_name"] == region_name].sort_values("month")
        label = df_region["region_label"].iloc[0]

        ax.plot(
            df_region["month"],
            df_region["wind_ms_monthly"],
            marker="o",
            linewidth=2.0,
            label=label,
        )

    ax.set_xticks(months)
    ax.set_xticklabels(month_labels)

    ax.set_xlabel("Month")
    ax.set_ylabel("Mean monthly 10 m wind speed (m/s)")
    ax.set_title(
        f"Regional Monthly Mean 10 m Wind Speed – ERA5-Land, Puerto Rico ({year})"
    )

    # Light grid, similar to your temperature plot
    ax.grid(True, linestyle="--", alpha=0.4)

    # Legend in a comfortable spot
    ax.legend(title="Representative Regions", loc="best")

    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300)
        print(f"[DONE] Saved figure to: {output_path.resolve()}")


# -------------------------------------------------------------------
# 6. Main
# -------------------------------------------------------------------

def main() -> None:
    """Main driver: coordinates → monthly means → figure."""
    # 1) Station IDs list
    station_ids = [cfg["station_id"] for cfg in REPRESENTATIVE_STATIONS.values()]

    # 2) Load coordinates for those stations (from daily_temps_pr.csv)
    coords_df = load_station_coordinates(TEMPS_CSV_FOR_COORDS, station_ids)

    # 3) Compute monthly mean wind for each representative region
    df_monthly = compute_monthly_wind_at_stations(
        year=TARGET_YEAR,
        station_config=REPRESENTATIVE_STATIONS,
        station_coords=coords_df,
    )

    # 4) Plot and save
    plot_monthly_wind_lines(
        df_monthly,
        year=TARGET_YEAR,
        output_path=OUT_FIG,
    )


if __name__ == "__main__":
    main()
