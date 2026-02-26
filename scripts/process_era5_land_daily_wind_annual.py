#!/usr/bin/env python3
"""
process_era5_land_daily_wind_annual.py

Process ERA5-Land *daily* 10 m wind into an annual mean wind speed map
for Puerto Rico.

Inputs
------
- ZIP files in:
    data/raw/era5_land/daily_wind/
      era5_land_daily_wind10m_pr_2020_01.zip
      ...
      era5_land_daily_wind10m_pr_2020_12.zip

Each ZIP contains one NetCDF per variable (u10 and v10).

Output
------
- Annual mean 10 m wind speed (m/s) as NetCDF:

    data/processed/era5_land/wind/era5_land_wind10m_pr_2020_annual.nc
"""

from pathlib import Path
import zipfile

import numpy as np
import xarray as xr

RAW_DIR = Path("data/raw/era5_land/daily_wind")
OUT_DIR = Path("data/processed/era5_land/wind")
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR = 2020


def open_month_dataset(year: int, month: int) -> xr.Dataset:
    """
    For a given YEAR-MONTH:

    - Unzip the corresponding ZIP file into a temporary folder.
    - Open all NetCDF files in that folder with open_mfdataset,
      which merges u10 and v10 by coordinates.

    Returns
    -------
    ds_month : xr.Dataset
        Dataset with at least u10 and v10 and a daily time dimension.
    """
    zip_path = RAW_DIR / f"era5_land_daily_wind10m_pr_{year}_{month:02d}.zip"
    extract_dir = RAW_DIR / f"unzipped_{year}_{month:02d}"
    extract_dir.mkdir(exist_ok=True)

    # Unzip if not already extracted
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    # Open all NetCDFs in that folder, merging by coords
    ds_month = xr.open_mfdataset(str(extract_dir / "*.nc"), combine="by_coords")

    # Handle possible variable name variants
    # (some versions use '10m_u_component_of_wind' instead of 'u10')
    if "u10" not in ds_month and "10m_u_component_of_wind" in ds_month:
        ds_month = ds_month.rename({"10m_u_component_of_wind": "u10"})
    if "v10" not in ds_month and "10m_v_component_of_wind" in ds_month:
        ds_month = ds_month.rename({"10m_v_component_of_wind": "v10"})

    return ds_month


def compute_annual_mean_wind(year: int) -> xr.Dataset:
    """
    Compute the annual mean 10 m wind speed (m/s) for a given year.

    Steps:
      - Loop over months 1–12
      - For each month, open merged u10/v10 dataset
      - Compute daily wind speed = sqrt(u10^2 + v10^2)
      - Concatenate all months along 'time'
      - Take mean over 'time'
    """
    ws_list = []

    for month in range(1, 13):
        print(f"[INFO] Processing {year}-{month:02d} ...")
        ds_month = open_month_dataset(year, month)

        u = ds_month["u10"]
        v = ds_month["v10"]

        ws = np.sqrt(u**2 + v**2)  # m/s
        ws_list.append(ws)

    # Concatenate all daily wind speed fields across the year
    ws_all = xr.concat(ws_list, dim="time")

    # Annual mean over time
    annual_ws = ws_all.mean(dim="time", skipna=True)

    # Name the variable nicely and return as Dataset
    annual_ds = annual_ws.to_dataset(name="annual_mean_wind10m")

    # Ensure lat/lon coordinate names are consistent
    if "latitude" in annual_ds.coords:
        annual_ds = annual_ds.rename({"latitude": "lat", "longitude": "lon"})

    return annual_ds


def main():
    print(f"[INFO] Computing annual mean 10 m wind for {YEAR} ...")

    annual_ds = compute_annual_mean_wind(YEAR)

    out_path = OUT_DIR / f"era5_land_wind10m_pr_{YEAR}_annual.nc"
    annual_ds.to_netcdf(out_path)

    print(f"[DONE] Saved annual mean wind to:")
    print(f"       {out_path}")


if __name__ == "__main__":
    main()
