#!/usr/bin/env python3
"""
make_temp_maps_monthly.py

Create a 3x4 grid of mean monthly temperature maps for Puerto Rico (2020),
reusing cartographic helpers from make_temp_map.py.

- Reads data/processed/daily_temps_pr.csv
- Computes mean monthly Tavg per station (°C)
- Plots 12 subplots (Jan..Dec) with consistent styling and shared colorbar
"""

import os
import calendar

import matplotlib
matplotlib.use("Agg")  # render to file only

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

# Import cartographic pieces from the annual-map script
from make_temp_map import (
    CSV as DAILY_TEMPS_CSV,
    COAST,
    MUNI,
    load_coastline_union,
    load_municipalities,
    style_axes,
    plot_base_map,
    add_north_arrow,
)

# Output path
OUT_PNG = "outputs/maps/temp_scatter_2020_monthly_grid.png"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)


# ---------------------------------------------------------------------------
# Data prep: mean monthly temperature per station
# ---------------------------------------------------------------------------

def load_monthly_temperature_points(csv_path: str) -> gpd.GeoDataFrame:
    """
    Load daily station temperatures and compute mean monthly Tavg per station.

    Returns
    -------
    GeoDataFrame with columns:
        ['station', 'name', 'lat', 'lon', 'month', 'tmean_c', 'geometry']
    where tmean_c is mean monthly temperature in °C.
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])

    # Ensure we have a usable daily mean: use tavg_c if present,
    # otherwise (tmin_c + tmax_c) / 2.
    if "tavg_c" not in df.columns:
        raise ValueError("Expected column 'tavg_c' in daily_temps_pr.csv")

    df["tavg_c"] = df["tavg_c"].fillna(
        (df["tmin_c"] + df["tmax_c"]) / 2.0
    )

    # Focus on 2020 explicitly (in case the file later contains more years)
    df = df[df["date"].dt.year == 2020].copy()

    # Month index (1 = Jan ... 12 = Dec)
    df["month"] = df["date"].dt.month

    # Mean monthly temperature per station
    mean_monthly = (
        df.groupby(["station", "name", "lat", "lon", "month"], as_index=False)["tavg_c"]
          .mean()
          .rename(columns={"tavg_c": "tmean_c"})
    )

    # Drop rows where tmean_c is completely missing (should be rare)
    mean_monthly = mean_monthly.dropna(subset=["tmean_c"])

    # Convert to GeoDataFrame (WGS84)
    gdf = gpd.GeoDataFrame(
        mean_monthly,
        geometry=gpd.points_from_xy(mean_monthly["lon"], mean_monthly["lat"]),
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
    Build a 3x4 grid of monthly mean temperature maps.

    All panels share:
      - same extent & projection
      - same color scale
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
    vmin = pts_monthly["tmean_c"].min()
    vmax = pts_monthly["tmean_c"].max()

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
            c=month_pts["tmean_c"],
            cmap="coolwarm",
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

        # Remove x-labels and x tick labels except on bottom row
        if row < nrows - 1:
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)

        # Remove y-labels and y tick labels except on first column
        if col > 0:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)

    # --- North arrow removed (we don't need it in this figure) ---
    # add_north_arrow(axes[-1], x=0.90, y=0.12, length=0.10)

    # --- Shared colorbar on the right, shorter than the full figure ---
    # left, bottom, width, height (in figure coordinates)
    # bottom=0.18, height=0.64 → spans from 0.18 to 0.82, roughly matching
    # the vertical extent of the three rows of maps.
    cbar_ax = fig.add_axes([0.93, 0.17, 0.015, 0.58])
    cbar = fig.colorbar(
        scatter_for_cbar,
        cax=cbar_ax,
        orientation="vertical",
    )
    cbar.set_label("Mean monthly temperature (°C)", fontsize=11)

    # Figure-level title – lowered a bit
    fig.suptitle(
        "Mean Monthly Temperature (°C) — Puerto Rico, 2020",
        fontsize=16,
        y=0.88,   # was 0.98; now closer to the plots
    )

    # Adjust layout so subplots don't extend under the colorbar
    # and leave a little space at top for the title.
    fig.tight_layout(rect=[0.01, 0.03, 0.92, 0.94])

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load monthly temperature points
    pts_monthly = load_monthly_temperature_points(DAILY_TEMPS_CSV)

    # 2. Load coastline and municipios (reusing the same functions)
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)

    # 3. Build the 12-panel figure
    fig = create_monthly_grid_figure(pts_monthly, coast_union, muni_clip)

    # 4. Save to file
    fig.savefig(OUT_PNG, dpi=300)
    print(f"Saved monthly grid map to: {OUT_PNG}")


if __name__ == "__main__":
    main()
