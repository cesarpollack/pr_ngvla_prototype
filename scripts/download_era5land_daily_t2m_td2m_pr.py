#!/usr/bin/env python3
"""
download_era5land_daily_t2m_td2m_pr.py

Download ERA5-Land *daily mean* 2 m temperature and 2 m dewpoint temperature
over Puerto Rico, one NetCDF per month, to avoid CDS "cost limits exceeded".

Dataset:
  derived-era5-land-daily-statistics

Output:
  data/raw/era5/rh/era5land_daily_t2m_td2m_<year>_<month>.nc
"""

import argparse
import pathlib
import cdsapi


def parse_args():
    ap = argparse.ArgumentParser(
        description="Download ERA5-Land DAILY T2m & Td2m for Puerto Rico"
    )
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--outdir", type=str, default="data/raw/era5/rh")
    ap.add_argument(
        "--area",
        type=float,
        nargs=4,
        metavar=("N", "W", "S", "E"),
        default=[18.55, -68.00, 17.50, -65.00],
        help="Bounding box [N W S E] for ERA5-Land (default = Puerto Rico)",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    year = args.year
    outdir = pathlib.Path(args.outdir)
    area = args.area

    outdir.mkdir(parents=True, exist_ok=True)

    client = cdsapi.Client()
    dataset = "derived-era5-land-daily-statistics"

    days = [f"{d:02d}" for d in range(1, 32)]
    months = [f"{m:02d}" for m in range(1, 13)]

    print(f"[INFO] ERA5-Land DAILY T2m & Td2m downloader")
    print(f"[INFO] Year : {year}")
    print(f"[INFO] Out  : {outdir}")
    print(f"[INFO] Area : N={area[0]} W={area[1]} S={area[2]} E={area[3]}")

    for m in months:
        target = outdir / f"era5land_daily_t2m_td2m_{year}_{m}.nc"
        if target.exists():
            print(f"[INFO] Skipping existing file: {target}")
            continue

        request = {
            "variable": [
                "2m_temperature",
                "2m_dewpoint_temperature",
            ],
            "year": str(year),
            "month": [m],
            "day": days,
            "daily_statistic": "daily_mean",
            "time_zone": "utc",
            "frequency": "1_hourly",
            "area": area,  # [N, W, S, E]
        }

        print(f"[INFO] Requesting: {target}")
        client.retrieve(dataset, request, str(target))
        print(f"[OK] Saved {target}")

    print("[DONE] Finished downloading 12 monthly files.")


if __name__ == "__main__":
    main()
