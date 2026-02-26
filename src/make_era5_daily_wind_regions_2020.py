#!/usr/bin/env python3
"""
make_era5_daily_wind_regions_2020.py

Builds a daily, region-aggregated table of 10 m wind components (U10, V10)
for Puerto Rico from ERA5-Land data.

Inputs
------
- 12 ZIP files in: data/raw/era5_land/daily_wind/
  with names like:
      era5_land_daily_wind10m_pr_2020_01.zip
      era5_land_daily_wind10m_pr_2020_02.zip
      ...
      era5_land_daily_wind10m_pr_2020_12.zip

  Each ZIP is expected to contain:
    - 10m_u_component_of_wind_0_daily-mean.nc
    - 10m_v_component_of_wind_0_daily-mean.nc

Outputs
-------
CSV:
    data/processed/era5_daily_wind_regions_2020.csv

Columns:
    region         : region label (string)
    date           : date (YYYY-MM-DD)
    u10_ms         : daily mean zonal wind (m/s, positive eastward)
    v10_ms         : daily mean meridional wind (m/s, positive northward)
    wind_speed_ms  : daily mean wind speed (sqrt(u10^2 + v10^2))

Region definitions
------------------
5 climate-based regions of Puerto Rico:

- North Coast:    lat >= 18.30
- South Coast:    lat <= 18.00
- East Region:    lon >= -66.00
- West Region:    lon <= -67.10
- Interior:       18.00 < lat < 18.30  AND  -67.10 < lon < -66.00
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DEFAULT_ZIP_DIR = Path("data/raw/era5_land/daily_wind")
DEFAULT_OUT_CSV = Path("data/processed/era5_daily_wind_regions_2020.csv")
DEFAULT_YEAR = 2020

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)


# ---------------------------------------------------------------------
# Region definition helper (5 regions)
# ---------------------------------------------------------------------

def assign_region(lat: float, lon: float) -> str | None:
    """
    Assign ERA5 grid cell to one of 5 climate regions of Puerto Rico.

    FINAL BOUNDARIES:

    - North Coast:    lat >= 18.30
    - South Coast:    lat <= 18.00
    - East Region:    lon >= -66.00
    - West Region:    lon <= -67.10
    - Interior:       18.00 < lat < 18.30  AND  -67.10 < lon < -66.00
    """

    # Only main PR island area
    if not (17.8 <= lat <= 18.6 and -67.5 <= lon <= -65.5):
        return None

    # East first (trade-wind exposed coast)
    if lon >= -66.00:
        return "East"

    # West (Mona Passage influence)
    if lon <= -67.10:
        return "West"

    # North Coast
    if lat >= 18.30:
        return "North Coast"

    # South Coast
    if lat <= 18.00:
        return "South Coast"

    # Interior mountains (Cordillera Central)
    if 18.00 < lat < 18.30 and -67.10 < lon < -66.00:
        return "Interior"

    return None


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def detect_single_var_name(ds: xr.Dataset, prefer: list[str]) -> str:
    """
    From a Dataset, pick the variable name to use.

    Parameters
    ----------
    ds : xr.Dataset
    prefer : list of strings
        Candidate names to prefer (e.g., ["u10", "10m_u_component_of_wind"]).

    Returns
    -------
    var_name : str

    Raises
    ------
    KeyError if no suitable variable is found.
    """
    data_vars = list(ds.data_vars)
    lower_map = {name.lower(): name for name in data_vars}

    # try preferred names
    for cand in prefer:
        if cand in data_vars:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    # otherwise, if there is exactly one variable, use it
    if len(data_vars) == 1:
        return data_vars[0]

    raise KeyError(f"Could not uniquely identify variable in dataset. "
                   f"Data vars: {data_vars}")


def detect_time_coord_name(ds: xr.Dataset) -> str:
    """
    Detect the coordinate name to use as time axis.

    Many ERA5 files use 'time', but some use 'valid_time'.
    """
    for cand in ["time", "valid_time"]:
        if cand in ds.coords:
            return cand
    raise KeyError(f"Could not find a time-like coordinate in dataset. "
                   f"Coords: {list(ds.coords)}")


def process_one_month_zip(zip_path: Path) -> pd.DataFrame:
    """
    Process a single monthly ZIP file:

    - Extract U and V NetCDF to a temp dir
    - Open them with xarray
    - Merge U and V into one Dataset
    - Collapse ensemble dimension if present
    - Ensure we have a time coord (time or valid_time)
    - Resample (if needed) to daily
    - Convert to DataFrame
    - Assign regions
    - Group by region, date

    Returns
    -------
    DataFrame with columns:
        region, date, u10_ms, v10_ms, wind_speed_ms
    """
    logging.info(f"Processing ZIP: {zip_path.name}")

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)

        # Extract files
        u_nc = None
        v_nc = None

        with ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith(".nc"):
                    out_path = tmpdir / Path(info.filename).name
                    with zf.open(info, "r") as src, open(out_path, "wb") as dst:
                        dst.write(src.read())
                    fname_lower = out_path.name.lower()
                    if "_u_" in fname_lower:
                        u_nc = out_path
                    elif "_v_" in fname_lower:
                        v_nc = out_path

        if u_nc is None or v_nc is None:
            raise FileNotFoundError(
                f"Could not find both U and V NetCDF files in {zip_path}"
            )

        logging.info(f"  U file: {u_nc.name}")
        logging.info(f"  V file: {v_nc.name}")

        # Open datasets
        ds_u = xr.open_dataset(u_nc)
        ds_v = xr.open_dataset(v_nc)

        # Detect variable names
        u_var = detect_single_var_name(ds_u, ["u10", "10m_u_component_of_wind"])
        v_var = detect_single_var_name(ds_v, ["v10", "10m_v_component_of_wind"])

        logging.info(f"  Detected U variable: {u_var}")
        logging.info(f"  Detected V variable: {v_var}")

        # Rename to standard names and merge
        ds_u = ds_u.rename({u_var: "u10_ms"})
        ds_v = ds_v.rename({v_var: "v10_ms"})

        ds_uv = xr.merge([ds_u, ds_v])

        # If there is an ensemble dimension (e.g. 'number'), average over it
        if "number" in ds_uv.dims:
            ds_uv = ds_uv.mean("number")

        # Detect time coordinate name ('time' or 'valid_time')
        time_name = detect_time_coord_name(ds_uv)
        logging.info(f"  Using time coordinate: {time_name}")

        ds_uv = ds_uv.sortby(time_name)

        # Data are daily-mean, but resample is safe (idempotent for daily freq)
        ds_daily = ds_uv.resample({time_name: "1D"}).mean()

        # Convert to DataFrame: time, lat, lon, u10_ms, v10_ms
        df = ds_daily.to_dataframe().reset_index()
        df = df.dropna(subset=["u10_ms", "v10_ms", "latitude", "longitude", time_name])

        # Assign regions
        df["region"] = [
            assign_region(lat, lon)
            for lat, lon in zip(df["latitude"].values, df["longitude"].values)
        ]
        df = df[~df["region"].isna()].copy()

        if df.empty:
            logging.warning(
                f"No grid cells in {zip_path.name} fell into any region. "
                f"Check assign_region() latitude/longitude ranges."
            )
            return pd.DataFrame(columns=["region", "date", "u10_ms", "v10_ms", "wind_speed_ms"])

        # Group by region and date
        df["date"] = df[time_name].dt.date
        grouped = df.groupby(["region", "date"], as_index=False)[["u10_ms", "v10_ms"]].mean()
        grouped["wind_speed_ms"] = np.sqrt(
            grouped["u10_ms"] ** 2 + grouped["v10_ms"] ** 2
        )

        return grouped


def build_daily_regional_table(zip_dir: Path, year: int) -> pd.DataFrame:
    """
    From ERA5-Land monthly ZIPs, build a daily table of region-mean U10/V10.

    Returns
    -------
    DataFrame with columns:
        region, date, u10_ms, v10_ms, wind_speed_ms
    """
    pattern = f"era5_land_daily_wind10m_pr_{year:04d}_*.zip"
    zip_files = sorted(zip_dir.glob(pattern))

    if not zip_files:
        raise FileNotFoundError(f"No ZIP files matching {pattern} found in {zip_dir}")

    logging.info(f"Found {len(zip_files)} ZIP files for year {year}")

    monthly_tables: list[pd.DataFrame] = []

    for zpath in zip_files:
        df_month = process_one_month_zip(zpath)
        if not df_month.empty:
            monthly_tables.append(df_month)

    if not monthly_tables:
        raise RuntimeError(
            "No monthly tables produced — check region definitions and input files."
        )

    # Combine all months and collapse any overlaps
    df_all = pd.concat(monthly_tables, ignore_index=True)
    df_all = (
        df_all.groupby(["region", "date"], as_index=False)[["u10_ms", "v10_ms", "wind_speed_ms"]]
        .mean()
        .sort_values(["region", "date"])
        .reset_index(drop=True)
    )

    return df_all


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build daily ERA5-Land 10 m wind (U10, V10, speed) "
                    "table aggregated by 5 Puerto Rico regions."
    )
    ap.add_argument(
        "--zip-dir",
        type=Path,
        default=DEFAULT_ZIP_DIR,
        help=f"Directory with ERA5-Land wind ZIPs "
             f"(default: {DEFAULT_ZIP_DIR})",
    )
    ap.add_argument(
        "--year",
        type=int,
        default=DEFAULT_YEAR,
        help=f"Year to process (default: {DEFAULT_YEAR})",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=DEFAULT_OUT_CSV,
        help=f"Output CSV path (default: {DEFAULT_OUT_CSV})",
    )

    args = ap.parse_args(argv)

    logging.info(f"ZIP directory : {args.zip_dir}")
    logging.info(f"Year          : {args.year}")
    logging.info(f"Output CSV    : {args.out_csv}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    df_daily = build_daily_regional_table(args.zip_dir, args.year)

    df_daily.to_csv(args.out_csv, index=False)
    logging.info(f"✓ Wrote daily regional table: {args.out_csv}")
    logging.info("Columns: region,date,u10_ms,v10_ms,wind_speed_ms")


if __name__ == "__main__":
    main()
