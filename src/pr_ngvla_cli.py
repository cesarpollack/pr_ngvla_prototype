#!/usr/bin/env python3
"""
pr_ngvla_cli.py — Minimal processing for PR ngVLA metereological data

Inputs
------
1) Stations CSV (from get_stations_pr.sh)
   Expected columns (case-insensitive): id|station, name, latitude|lat, longitude|lon

2) Tall daily temps CSV (from get_temp_pr_cdo.sh)
   Required columns (case-insensitive): station, date, datatype, value
   'value' units are tenths of °C (GHCND)

Output
------
Daily CSV with columns:
  station,name,lat,lon,date,tmin_c,tmax_c,tavg_c
where tavg_c uses NOAA TAVG when present; otherwise (tmax_c + tmin_c)/2.

Notes
-----
- Column names are normalized to lower-case with stripped spaces for robust handling.
- Validation uses a single shared helper to keep style consistent.
- Design aims for readability and future scaling to HPC environments.
"""

import argparse
from typing import Iterable, Sequence
import math
import pandas as pd


# ----------------------------- Helpers ------------------------------------- #

def normalize_columns(df: pd.DataFrame, *, lower: bool = True, strip: bool = True) -> pd.DataFrame:
    """
    Return a DataFrame with normalized column labels.
    By default, trims whitespace and lowercases names to avoid subtle mismatches.
    """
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
    """
    Raise a clear error if any required columns are missing.
    Uses a consistent style across all loaders.
    """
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
    """
    Return the first column name from `candidates` that exists in df.columns.
    Useful to accept common variants (e.g., 'id' or 'station', 'latitude' or 'lat').
    """
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(f"None of the candidate columns are present: {candidates}")


# ------------------------------ Loaders ------------------------------------ #

def load_stations(path: str) -> pd.DataFrame:
    """
    Read stations CSV and return a standardized table:
      columns -> ['station', 'name', 'lat', 'lon']
      unique rows, lowercase/trimmed headers handled.
    Accepts common column variants to reduce fragility.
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


def load_tall_temps(path: str) -> pd.DataFrame:
    """
    Read tall-format daily temps CSV and pivot to wide per (station, date).
    Input must contain: station, date, datatype, value (case-insensitive).
    Returns a table with index columns (station, date) and optional value columns TMIN/TMAX/TAVG.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = normalize_columns(df)

    require_columns(df, required={"station", "date", "datatype", "value"}, context="tall temps")

    df["datatype"] = df["datatype"].astype(str).str.strip().str.upper()
    df = df[df["datatype"].isin({"TMIN", "TMAX", "TAVG"})].copy()

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date", "value"])

    wide = (
        df.pivot_table(
            index=["station", "date"],
            columns="datatype",
            values="value",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )

    return wide


# -------------------------- Transformations -------------------------------- #

def compute_daily_means(wide: pd.DataFrame) -> pd.DataFrame:
    """
    Convert tenths of °C -> °C and compute tavg_c:
      - use observed TAVG if present
      - otherwise (TMAX + TMIN)/2 when both exist
    Returns: ['station', 'date', 'tmin_c', 'tmax_c', 'tavg_c']
    """
    out = wide.copy()

    # Convert tenths °C to °C, preserving missing columns gracefully
    if "TMIN" in out.columns:
        out["tmin_c"] = out["TMIN"].astype("float64") / 10.0
    else:
        out["tmin_c"] = math.nan

    if "TMAX" in out.columns:
        out["tmax_c"] = out["TMAX"].astype("float64") / 10.0
    else:
        out["tmax_c"] = math.nan

    if "TAVG" in out.columns:
        tavg_obs_c = out["TAVG"].astype("float64") / 10.0
    else:
        tavg_obs_c = pd.Series(math.nan, index=out.index)

    tavg_from_pair = (out["tmin_c"] + out["tmax_c"]) / 2.0
    out["tavg_c"] = tavg_obs_c.combine_first(tavg_from_pair)

    return out[["station", "date", "tmin_c", "tmax_c", "tavg_c"]]


def join_coords(daily: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join station metadata onto daily temps and return ordered columns.
    """
    merged = daily.merge(stations, on="station", how="left")
    cols = ["station", "name", "lat", "lon", "date", "tmin_c", "tmax_c", "tavg_c"]
    return merged[cols].sort_values(["station", "date"]).reset_index(drop=True)


# ------------------------------- CLI --------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    """
    CLI entry point:
      --stations  Path to stations CSV
      --temps     Path to tall temps CSV
      --out-daily Output path for final daily CSV
    """
    ap = argparse.ArgumentParser(
        description="Build daily station table with TMIN/TMAX/TAVG in °C"
    )
    ap.add_argument("--stations", required=True, help="Path to stations CSV (get_stations_pr.sh)")
    ap.add_argument("--temps", required=True, help="Path to tall temps CSV (get_temp_pr_cdo.sh)")
    ap.add_argument("--out-daily", required=True, help="Output CSV path for clean daily table")
    args = ap.parse_args(argv)

    stations = load_stations(args.stations)
    wide = load_tall_temps(args.temps)
    daily = compute_daily_means(wide)
    out = join_coords(daily, stations)

    out.to_csv(args.out_daily, index=False)
    print(f"✓ Wrote daily table: {args.out_daily}")
    print("Columns: station,name,lat,lon,date,tmin_c,tmax_c,tavg_c")


if __name__ == "__main__":
    main()

