#!/usr/bin/env python3
"""
pr_ngvla_wind_cli.py — Build daily AWND table for PR ngVLA project

Inputs
------
1) Stations CSV (from get_stations_pr.sh)
   Expected columns (case-insensitive): id|station, name, latitude|lat, longitude|lon

2) Tall daily wind CSV (from get_wind_pr_cdo.sh)
   Required columns (case-insensitive): station, date, datatype, value
   Uses datatype == 'AWND' (Average daily wind speed, m/s)

Output
------
Daily CSV with columns:
  station,name,lat,lon,date,awnd_ms
"""

import argparse
from typing import Iterable, Sequence
import pandas as pd


# ----------------------------- Helpers ------------------------------------- #

def normalize_columns(df: pd.DataFrame, *, lower: bool = True, strip: bool = True) -> pd.DataFrame:
    """Normalize column names (lowercase + strip)."""
    cols = []
    for c in df.columns:
        if strip:
            c = c.strip()
        if lower:
            c = c.lower()
        cols.append(c)
    df.columns = cols
    return df


def require_columns(df: pd.DataFrame, required: Iterable[str], *, context: str = "") -> None:
    """Raise a clear error if any required columns are missing."""
    df_cols = set(df.columns)
    req = set(required)
    missing = req - df_cols
    if missing:
        ctx = f" for {context}" if context else ""
        raise ValueError(
            f"Missing columns{ctx}: {sorted(missing)}. "
            f"Available: {sorted(df_cols)}"
        )


def pick_first_present(df: pd.DataFrame, candidates: Sequence[str]) -> str:
    """Return first existing column from candidates."""
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"None of the candidate columns are present: {candidates}")


# ------------------------------ Loaders ------------------------------------ #

def load_stations(path: str) -> pd.DataFrame:
    """
    Read stations CSV and return:
      ['station', 'name', 'lat', 'lon']
    """
    df = pd.read_csv(path)
    df = normalize_columns(df)

    require_columns(df, required={"name"}, context="stations file")

    id_col = pick_first_present(df, ("station", "id"))
    lat_col = pick_first_present(df, ("latitude", "lat"))
    lon_col = pick_first_present(df, ("longitude", "lon"))

    out = df.rename(
        columns={
            id_col: "station",
            "name": "name",
            lat_col: "lat",
            lon_col: "lon",
        }
    )[["station", "name", "lat", "lon"]].drop_duplicates()

    return out


def load_wind_awnd(path: str) -> pd.DataFrame:
    """
    Read tall-format daily wind CSV and extract AWND.

    Input columns: station, date, datatype, value
    Output: ['station', 'date', 'awnd_ms']

    AWND units (GHCND) are m/s.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = normalize_columns(df)

    require_columns(df, required={"station", "date", "datatype", "value"}, context="tall wind (AWND)")

    df["datatype"] = df["datatype"].astype(str).str.strip().str.upper()
    df = df[df["datatype"] == "AWND"].copy()

    if df.empty:
        return pd.DataFrame(columns=["station", "date", "awnd_ms"])

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"])

    df = df.rename(columns={"value": "awnd_ms"})
    return df[["station", "date", "awnd_ms"]]


# -------------------------- Join & CLI ------------------------------------- #

def join_coords_wind(wind: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join station metadata onto wind table and return:
      ['station', 'name', 'lat', 'lon', 'date', 'awnd_ms']
    """
    merged = wind.merge(stations, on="station", how="left")
    cols = ["station", "name", "lat", "lon", "date", "awnd_ms"]
    return merged[cols].sort_values(["station", "date"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build daily station table with AWND wind speed in m/s"
    )
    ap.add_argument("--stations", required=True, help="Path to stations CSV (get_stations_pr.sh)")
    ap.add_argument("--wind", required=True, help="Path to tall wind CSV (AWND, get_wind_pr_cdo.sh)")
    ap.add_argument("--out-daily", required=True, help="Output CSV path for daily wind table")
    args = ap.parse_args(argv)

    stations = load_stations(args.stations)
    wind = load_wind_awnd(args.wind)

    if wind.empty:
        print("WARNING: No AWND records found in wind file. Writing empty table.")
        out = join_coords_wind(wind, stations)
    else:
        out = join_coords_wind(wind, stations)

    out.to_csv(args.out_daily, index=False)
    print(f"✓ Wrote daily wind table: {args.out_daily}")
    print("Columns: station,name,lat,lon,date,awnd_ms (AWND in m/s)")


if __name__ == "__main__":
    main()
