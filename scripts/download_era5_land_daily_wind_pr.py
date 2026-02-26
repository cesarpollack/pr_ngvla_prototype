#!/usr/bin/env python3
"""
download_era5_land_daily_wind_pr.py

Download ERA5-Land *daily* 10 m wind components (u10, v10) over Puerto Rico
using the Copernicus Climate Data Store (CDS) API.

Dataset:
    "ERA5-Land post-processed daily statistics from 1950 to present"
    CDS ID: "derived-era5-land-daily-statistics"

We request:
    - Daily *mean* 10 m wind components:
        * 10m_u_component_of_wind  (m s-1)
        * 10m_v_component_of_wind  (m s-1)
    - Frequency: 1_hourly (use all hourly data to make the daily mean)
    - Time zone: UTC+00:00 (statistics aligned to UTC days)
    - Spatial subset: bounding box around Puerto Rico

Output:
    - One ZIP file per YEAR-MONTH, each ZIP contains NetCDF files
      (one per variable) in:

        data/raw/era5_land/daily_wind/era5_land_daily_wind10m_pr_YYYY_MM.zip

Requirements:
    - `cdsapi` installed in your conda env
    - A valid ~/.cdsapirc with CDS URL and API key
    - Licence for this dataset accepted in the CDS web UI
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cdsapi


# ---------------------------- User configuration ---------------------------- #

# Years you want to download.
# NOTE: range(2020, 2021) -> [2020] only.
YEARS: Iterable[int] = range(2020, 2021)

# Output directory (relative to your project root)
OUTDIR = Path("data/raw/era5_land/daily_wind")

# CDS dataset ID for ERA5-Land *daily statistics*
DATASET = "derived-era5-land-daily-statistics"

# Geographic area for Puerto Rico (and nearby islands):
# IMPORTANT: CDS expects [North, West, South, East] in degrees.
# Longitudes West of Greenwich are NEGATIVE.
AREA_PR = [
    18.8,   # North latitude
    -68.5,  # West longitude
    17.5,   # South latitude
    -65.0,  # East longitude
]


# --------------------------- Request builders ------------------------------- #

def build_request_for_month(year: int, month: int) -> dict:
    """
    Build the CDS API request dictionary for a single YEAR and MONTH.

    Parameters
    ----------
    year : int
        Year to download (e.g., 2020).
    month : int
        Month to download, from 1 to 12.

    Returns
    -------
    request : dict
        Dictionary in the format expected by cdsapi.Client().retrieve().
    """
    # Month as zero-padded string: "01", "02", ..., "12"
    month_str = f"{month:02d}"

    # Days 01–31. Daily stats app will ignore invalid dates (e.g., 31 Feb).
    days = [f"{d:02d}" for d in range(1, 32)]

    request = {
        # ERA5-Land / ERA5 family daily stats use product_type="reanalysis"
        "product_type": "reanalysis",

        # Variables we want: daily mean 10 m wind components (in m s-1)
        "variable": [
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
        ],

        # Time period selection
        "year": f"{year}",
        "month": [month_str],
        "day": days,  # all days; invalid ones are dropped internally

        # How to aggregate from hourly to daily:
        #   - daily_statistic:  "daily_mean", "daily_max", or "daily_min"
        #   - time_zone:        reference time zone for the daily period
        #   - frequency:        sub-daily sampling step (1, 3, or 6 hours)
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",

        # Spatial subset: [North, West, South, East]
        "area": AREA_PR,

        # Output format:
        # The daily stats entry returns NetCDF packaged in a ZIP file.
        "format": "zip",
    }

    return request


# --------------------------- Download helpers ------------------------------- #

def download_month(
    client: cdsapi.Client,
    year: int,
    month: int,
    outdir: Path = OUTDIR,
) -> Path:
    """
    Download ERA5-Land daily 10 m wind for a specific YEAR–MONTH.

    Parameters
    ----------
    client : cdsapi.Client
        An instance of the CDS API client.
    year : int
        Year to download.
    month : int
        Month to download (1–12).
    outdir : Path
        Directory where the ZIP file will be saved.

    Returns
    -------
    target_path : Path
        Path to the downloaded ZIP file.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Example: era5_land_daily_wind10m_pr_2020_01.zip
    target_path = outdir / f"era5_land_daily_wind10m_pr_{year}_{month:02d}.zip"

    # If file already exists, we skip (useful when resuming long downloads).
    if target_path.exists():
        print(f"[SKIP] {target_path} already exists.")
        return target_path

    request = build_request_for_month(year, month)

    print(f"[INFO] Requesting ERA5-Land DAILY 10 m wind for {year}-{month:02d} ...")
    print(f"[INFO] Output file: {target_path}")

    # This sends the request to the CDS and downloads the ZIP.
    client.retrieve(DATASET, request, str(target_path))

    print(f"[DONE] Downloaded {target_path}")
    return target_path


# ----------------------------------- CLI ----------------------------------- #

def main() -> None:
    """
    Main entry point.

    Steps:
        1. Create CDS API client (reads ~/.cdsapirc).
        2. Loop over all requested YEARS and the 12 months.
        3. For each YEAR–MONTH, download one ZIP file
           with daily 10 m wind components over Puerto Rico.
    """
    client = cdsapi.Client()

    for year in YEARS:
        for month in range(1, 13):
            try:
                download_month(client, year, month, OUTDIR)
            except Exception as exc:
                # We keep going even if one month fails.
                print(f"[ERROR] Failed for {year}-{month:02d}: {exc}")


if __name__ == "__main__":
    main()
