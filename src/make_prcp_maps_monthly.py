#!/usr/bin/env python3
"""
make_prcp_maps_monthly.py

Create a 3x4 grid of total monthly precipitation maps for Puerto Rico (2020),
reusing cartographic helpers from make_temp_map.py.

- Reads data/processed/daily_prcp_pr.csv
- Computes total monthly precipitation per station (mm)
- Plots 12 subplots (Jan..Dec) with consistent styling and shared colorbar
"""

import os
import calendar

import matplotlib
matplotlib.use("Agg")  # render to file only

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

# Reuse cartographic helpers and paths from the temperature map
from make_temp_map import (
    COAST,
    MUNI,
    load_coastline_union,
    load_municipalities,
    style_axes,
    plot_base_map,
)

# Input & output paths
CSV_PRCP = "data/processed/daily_prcp_pr.csv"
OUT_PNG  = "outputs/maps/prcp_scatter_2020_monthly_grid.png"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)


# ---------------------------------------------------------------------------
# Data prep: total monthly precipitation per station
# ---------------------------------------------------------------------------

def load_monthly_precipitation_points(csv_path: str) -> gpd.GeoDataFrame:
    """
    Load daily station precipitation and compute total monthly precipitation.

    Expected columns in csv_path:
        ['station', 'name', 'lat', 'lon', 'date', 'prcp_mm']

    Returns
    -------
    GeoDataFrame with columns:
        ['station', 'name', 'lat', 'lon', 'month', 'prcp_month_mm', 'geometry']
    where prcp_month_mm is total monthly precipitation (mm).
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])

    # Keep only 2020 (in case the file later contains more years)
    df = df[df["date"].dt.year == 2020].copy()

    # Month index (1 = Jan ... 12 = Dec)
    df["month"] = df["date"].dt.month

    # Total monthly precipitation per station
    monthly = (
        df.groupby(["station", "name", "lat", "lon", "month"], as_index=False)["prcp_mm"]
          .sum()
          .rename(columns={"prcp_mm": "prcp_month_mm"})
    )

    # Convert to GeoDataFrame (WGS84)
    gdf = gpd.GeoDataFrame(
        monthly,
        geometry=gpd.points_from_xy(monthly["lon"], monthly["lat"]),
        crs="EPSG:4326",
    )

    return gdf


# ---------------------------------------------------------------------------
# Plotting: 12-panel small-multiples map
# ---------------------------------------------------------------------------

def create_monthly_grid_figure(
    pts_monthly: gpd.GeoDataFrame,
    coast_union,
    muni_clip: gpd.GeoDataFrame,
) -> plt.Figure:
    """
    Build a 3x4 grid of monthly precipitation maps.

    All panels share:
      - same extent & projection
      - same color scale (mm)
      - same base map

    Only the outer axes keep labels to avoid clutter.
    """
    nrows, ncols = 3, 4
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(14, 8),
        sharex=True,
        sharey=True,
    )
    axes = axes.ravel()

    # Global color scale across all months (important for comparison)
    vmin = pts_monthly["prcp_month_mm"].min()
    vmax = pts_monthly["prcp_month_mm"].max()

    scatter_for_cbar = None

    for idx, month in enumerate(range(1, 13)):
        ax = axes[idx]

        # Background: coastline + municipios
        plot_base_map(ax, coast_union, muni_clip)

        # Points for this month
        month_pts = pts_monthly[pts_monthly["month"] == month]

        scatter_for_cbar = ax.scatter(
            month_pts["lon"],
            month_pts["lat"],
            c=month_pts["prcp_month_mm"],
            cmap="Blues",   # sequential colormap for precipitation
            vmin=vmin,
            vmax=vmax,
            s=35,
            edgecolors="k",
            linewidths=0.3,
            zorder=3,
        )

        # Cartographic styling (ticks, limits, aspect)
        style_axes(ax)

        # Panel title: abbreviated month name
        ax.set_title(calendar.month_abbr[month], fontsize=11)

        # Remove repeated labels inside the grid (keep outer frame only)
        row = idx // ncols
        col = idx % ncols

        # Remove x-labels and tick labels except on bottom row
        if row < nrows - 1:
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)

        # Remove y-labels and tick labels except on first column
        if col > 0:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)

    # Shared colorbar on the right, aligned with the three rows of maps
    cbar_ax = fig.add_axes([0.93, 0.17, 0.015, 0.58])
    cbar = fig.colorbar(
        scatter_for_cbar,
        cax=cbar_ax,
        orientation="vertical",
    )
    cbar.set_label("Monthly precipitation (mm)", fontsize=11)

    # Figure-level title (same style as temperature figure)
    fig.suptitle(
        "Monthly Precipitation (mm) — Puerto Rico, 2020",
        fontsize=16,
        y=0.88,
    )

    # Adjust layout so subplots don't extend under the colorbar
    fig.tight_layout(rect=[0.01, 0.03, 0.92, 0.94])

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load monthly precipitation points
    pts_monthly = load_monthly_precipitation_points(CSV_PRCP)

    # 2. Load coastline and municipios (reusing the same functions)
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)

    # 3. Build the 12-panel figure
    fig = create_monthly_grid_figure(pts_monthly, coast_union, muni_clip)

    # 4. Save to file
    fig.savefig(OUT_PNG, dpi=300)
    print(f"Saved monthly precipitation grid map to: {OUT_PNG}")


if __name__ == "__main__":
    main()
