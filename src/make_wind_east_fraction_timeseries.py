#!/usr/bin/env python3
"""
make_wind_east_fraction_timeseries.py

Compute and plot the monthly fraction of easterly winds (trade-wind sector)
for the 5 representative regions of Puerto Rico.

Inputs
------
CSV with at least:
    region  : region label (string or int), 5 regions
    date    : daily timestamps (YYYY-MM-DD or ISO-8601)
    u10     : daily mean 10 m zonal wind (m/s, positive eastward)
    v10     : daily mean 10 m meridional wind (m/s, positive northward)

Output
------
- PNG (or PDF) figure with:
    x-axis: month (Jan..Dec)
    y-axis: fraction of days with wind *coming from* 45°–135° (easterly sector)
    one line per region.

Notes
-----
- Wind direction θ is in meteorological convention:
    θ = 0°  → wind from the North
    θ = 90° → wind from the East
    θ = 180°→ wind from the South
    θ = 270°→ wind from the West
- We define "easterly" as 45° ≤ θ < 135°.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_daily_regional_csv(path: str | Path) -> pd.DataFrame:
    """
    Load the daily regional U10/V10 CSV and normalize columns.

    Accepts either:
      - u10, v10
      - or u10_ms, v10_ms   (from make_era5_daily_wind_regions_2020.py)
    """
    df = pd.read_csv(path)
    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # We always require at least region + date
    required_base = {"region", "date"}
    missing_base = required_base - set(df.columns)
    if missing_base:
        raise ValueError(
            f"Missing required columns: {missing_base}. "
            f"Available: {sorted(df.columns)}"
        )

    # Detect wind component column names
    has_u10 = "u10" in df.columns
    has_v10 = "v10" in df.columns
    has_u10_ms = "u10_ms" in df.columns
    has_v10_ms = "v10_ms" in df.columns

    if not ((has_u10 and has_v10) or (has_u10_ms and has_v10_ms)):
        raise ValueError(
            "Need either (u10, v10) or (u10_ms, v10_ms) columns.\n"
            f"Available columns: {sorted(df.columns)}"
        )

    # Standardize to columns named 'u10' and 'v10'
    if has_u10_ms and has_v10_ms and not (has_u10 and has_v10):
        df = df.rename(columns={"u10_ms": "u10", "v10_ms": "v10"})

    # Parse dates
    df["date"] = pd.to_datetime(df["date"])

    return df[["region", "date", "u10", "v10"]]


def compute_wind_direction_deg(u: pd.Series, v: pd.Series) -> pd.Series:
    """
    Compute meteorological wind direction (degrees) from U and V components.

    Input:
    - u: zonal wind (m/s), positive toward East
    - v: meridional wind (m/s), positive toward North

    Output:
    - θ (degrees) in [0, 360):
        0°   = from North
        90°  = from East
        180° = from South
        270° = from West
    """
    # atan2(y, x) = atan2(v, u) gives direction of the vector (to where it blows)
    # Meteorological convention: direction wind COMES FROM
    # θ_from = atan2(-u, -v)  (swap and negate) → [−π, π]
    theta_rad = np.arctan2(-u, -v)  # radians
    theta_deg = np.degrees(theta_rad)
    # Map to [0, 360)
    theta_deg = (theta_deg + 360.0) % 360.0
    return theta_deg


def add_east_flag(df: pd.DataFrame,
                  east_min: float = 45.0,
                  east_max: float = 135.0) -> pd.DataFrame:
    """
    Add a boolean column 'is_east' indicating whether the wind direction
    is in the easterly sector [east_min, east_max).

    Parameters
    ----------
    east_min : float
        Lower bound for easterly sector (inclusive).
    east_max : float
        Upper bound for easterly sector (exclusive).
    """
    theta = compute_wind_direction_deg(df["u10"], df["v10"])
    df = df.copy()
    df["dir_deg"] = theta
    df["is_east"] = (theta >= east_min) & (theta < east_max)
    return df


def compute_monthly_east_fraction(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given daily data with 'region', 'date', 'is_east',
    compute the monthly fraction of days with easterly winds.

    Returns a tidy DataFrame with:
        region, month, east_fraction
    where month is 1..12.
    """
    # Add month
    df = df.copy()
    df["month"] = df["date"].dt.month

    # Group by region and month
    grouped = df.groupby(["region", "month"], dropna=False)

    out = grouped["is_east"].agg(
        east_days="sum",      # number of True
        total_days="count"    # all valid days
    ).reset_index()

    out["east_fraction"] = out["east_days"] / out["total_days"]
    return out[["region", "month", "east_fraction"]]


def plot_east_fraction_by_region(
    df_monthly: pd.DataFrame,
    title: str = "Monthly fraction of easterly winds (45°–135°)",
    outfile: str | Path | None = None,
) -> None:
    """
    Plot east_fraction vs month for each region.
    """
    regions = sorted(df_monthly["region"].unique())

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)

    for reg in regions:
        sub = df_monthly[df_monthly["region"] == reg]
        # Ensure months 1..12 in order
        sub = sub.sort_values("month")
        ax.plot(
            sub["month"],
            sub["east_fraction"],
            marker="o",
            linestyle="-",
            label=str(reg),
        )

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
         "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
        rotation=0,
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Fraction of days with easterly wind")
    ax.set_xlabel("Month")
    ax.set_title(title)

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(title="Region", frameon=False, ncol=3)

    fig.tight_layout()

    if outfile is not None:
        outfile = Path(outfile)
        fig.savefig(outfile, bbox_inches="tight")
        print(f"✓ Saved figure to: {outfile}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Compute monthly fraction of easterly winds (45°–135°) "
                    "for each region and plot a time series."
    )
    ap.add_argument(
        "--in-csv",
        required=True,
        help="Input CSV with columns: region,date,u10,v10 (daily data).",
    )
    ap.add_argument(
        "--out-csv",
        required=False,
        help="Optional output CSV for monthly east_fraction.",
    )
    ap.add_argument(
        "--out-fig",
        required=False,
        help="Optional path for PNG/PDF figure.",
    )

    args = ap.parse_args(argv)

    # Load daily data
    df_daily = load_daily_regional_csv(args.in_csv)

    # Add direction and east-flag
    df_daily = add_east_flag(df_daily, east_min=45.0, east_max=135.0)

    # Aggregate to monthly fractions
    df_monthly = compute_monthly_east_fraction(df_daily)

    if args.out_csv:
        out_csv = Path(args.out_csv)
        df_monthly.to_csv(out_csv, index=False)
        print(f"✓ Wrote monthly east_fraction table: {out_csv}")

    # Plot
    plot_east_fraction_by_region(
        df_monthly,
        title="Monthly fraction of easterly winds (45°–135°) by region (2020)",
        outfile=args.out_fig,
    )


if __name__ == "__main__":
    main()
