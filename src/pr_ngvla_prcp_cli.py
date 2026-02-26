#!/usr/bin/env python3
"""
pr_ngvla_prcp_cli.py — Process daily precipitation for PR ngVLA project.

Inputs
------
1) Stations CSV (from get_stations_pr.sh)
   Expected columns (case-insensitive):
       id|station, name, latitude|lat, longitude|lon

2) Tall daily precip CSV (from get_prcp_pr_cdo.sh)
   Required columns (case-insensitive):
       station, date, datatype, value
   'value' units for PRCP from CDO (GHCND, units=metric) is in mm.

Output
------
Daily CSV with columns:
    station, name, lat, lon, date, prcp_mm

Usage
-----
    ./src/pr_ngvla_prcp_cli.py \
        --stations data/raw/noaa/stations/stations_GHCND_2020_PR.csv \
        --tall-prcp data/raw/noaa/precip/precip_GHCND_2020_2020_tall.csv \
        --out-daily data/processed/daily_prcp_pr.csv
"""

import argparse
import os
from typing import List

import numpy as np
import pandas as pd


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names, strip spaces, remove leading '#'."""
    df = df.copy()
    new_cols = []
    for c in df.columns:
        c = c.strip()
        if c.startswith("#"):
            c = c.lstrip("#").strip()
        new_cols.append(c.lower())
    df.columns = new_cols
    return df


def require_columns(df: pd.DataFrame, required: set, context: str = "") -> None:
    """Ensure required columns are present."""
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {context}: {missing}")


def load_stations(path: str) -> pd.DataFrame:
    """Load station metadata and normalize column names."""
    df = pd.read_csv(path)
    df = normalize_columns(df)

    # Guess column names
    # id or station
    if "station" in df.columns:
        st_col = "station"
    elif "id" in df.columns:
        st_col = "id"
        df = df.rename(columns={"id": "station"})
    else:
        raise ValueError("Stations file must have 'station' or 'id' column.")

    # name
    if "name" not in df.columns:
        raise ValueError("Stations file must have a 'name' column.")

    # latitude / longitude
    lat_col_candidates: List[str] = ["latitude", "lat"]
    lon_col_candidates: List[str] = ["longitude", "lon"]

    for c in lat_col_candidates:
        if c in df.columns:
            lat_col = c
            break
    else:
        raise ValueError("Stations file must have a latitude/lat column.")

    for c in lon_col_candidates:
        if c in df.columns:
            lon_col = c
            break
    else:
        raise ValueError("Stations file must have a longitude/lon column.")

    out = df[["station", "name", lat_col, lon_col]].copy()
    out = out.rename(columns={lat_col: "lat", lon_col: "lon"})
    return out


def load_tall_prcp(path: str) -> pd.DataFrame:
    """Load tall daily precipitation table, filter PRCP, convert units.

    Expects columns: station, date, datatype, value
    # PRCP from CDO (GHCND, units=metric) is in mm.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = normalize_columns(df)

    require_columns(df, required={"station", "date", "datatype", "value"}, context="tall precip")

    df["datatype"] = df["datatype"].astype(str).str.strip().str.upper()
    df = df[df["datatype"] == "PRCP"].copy()

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"])

    # Aggregate in case there are multiple PRCP rows per station/day
    # CDO already returns PRCP in mm when units=metric, so we do NOT divide by 10.
    daily = (
        df.groupby(["station", "date"], as_index=False)["value"]
          .sum()
          .rename(columns={"value": "prcp_mm"})
    )


    return daily[["station", "date", "prcp_mm"]]


def join_coords(daily: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Join daily precip with station coordinates."""
    out = daily.merge(stations, on="station", how="left")
    # Reorder columns
    cols = ["station", "name", "lat", "lon", "date", "prcp_mm"]
    return out[cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Process daily precipitation for PR ngVLA.")
    parser.add_argument("--stations", required=True, help="Stations CSV (from get_stations_pr.sh)")
    parser.add_argument("--tall-prcp", required=True, help="Tall PRCP CSV from get_prcp_pr_cdo.sh")
    parser.add_argument("--out-daily", required=True, help="Output daily precip CSV")

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_daily), exist_ok=True)

    stations = load_stations(args.stations)
    daily_prcp = load_tall_prcp(args.tall_prcp)
    out = join_coords(daily_prcp, stations)

    out.to_csv(args.out_daily, index=False)
    print(f"✓ Wrote daily precip table: {args.out_daily}")
    print("Columns: station,name,lat,lon,date,prcp_mm")


if __name__ == "__main__":
    main()
