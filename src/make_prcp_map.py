#!/usr/bin/env python3
"""
make_prcp_map.py

Poster-ready map of annual precipitation over Puerto Rico.

- Reads daily_prcp_pr.csv (output from your precipitation processing pipeline)
- Computes annual precipitation per station (mm)
- Plots station markers colored by annual precipitation
- Shows coastline (including Mona, Vieques, Culebra) and 78 municipios

The style is matched to make_temp_map.py so both maps look consistent
on the poster.

This script is intentionally verbose and modular, with explanatory
comments aimed at helping you understand each processing step.
"""

import os

import matplotlib
matplotlib.use("Agg")  # render to file only (no GUI required)

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from shapely.geometry import box
from shapely.ops import unary_union
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ---------------------------------------------------------------------------
# Paths & basic configuration
# ---------------------------------------------------------------------------

# Metric CRS for geometric operations (UTM 20N, same as in make_temp_map.py)
METRIC_CRS = "EPSG:32620"

# Input data
CSV   = "data/processed/daily_prcp_pr.csv"
COAST = "data/external/noaa_pr_coastline/GSHHS_shp/h/GSHHS_h_L1.shp"  # high-res shoreline
MUNI  = "data/external/puerto_rico_counties/tl_2024_us_county/tl_2024_us_county.shp"

# Output figure (poster-style)
OUT_PNG = "outputs/maps/prcp_scatter_2020_poster.png"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

# Geographic extent (in degrees) for PR + Mona + Vieques + Culebra
# (identical to make_temp_map.py so both maps align visually)
X_LIM = (-68.0, -65.2)   # longitude (W is negative)
Y_LIM = (17.8, 18.6)     # latitude


# ---------------------------------------------------------------------------
# Helper formatters for degree-minute labels
# ---------------------------------------------------------------------------

def _degmin_formatter(value: float, hemi_positive: str, hemi_negative: str) -> str:
    """
    Convert decimal degrees into D°MM'H string with a hemisphere letter.

    Example: -66.5  ->  66°30'W
    """
    hemi = hemi_positive if value >= 0 else hemi_negative
    v = abs(value)
    deg = int(v)
    minutes = int(round((v - deg) * 60))

    # Handle rounding edge case (e.g., 17.9999 -> 18°00')
    if minutes == 60:
        deg += 1
        minutes = 0

    return f"{deg}°{minutes:02d}'{hemi}"


def lon_formatter(x, pos):
    """Formatter for longitude ticks."""
    return _degmin_formatter(x, hemi_positive="E", hemi_negative="W")


def lat_formatter(y, pos):
    """Formatter for latitude ticks."""
    return _degmin_formatter(y, hemi_positive="N", hemi_negative="S")


# ---------------------------------------------------------------------------
# Cartographic style helpers
# ---------------------------------------------------------------------------

def style_axes(ax: plt.Axes) -> None:
    """
    Apply consistent cartographic style to the axes:
    - Set geographic extent
    - Configure tick positions and formatting
    - Add axis labels for use in poster
    """
    # Map extent
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)

    # Evenly spaced ticks (1° in lon, 0.5° in lat)
    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    ax.xaxis.set_major_formatter(FuncFormatter(lon_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_formatter))

    # Ticks only on bottom and left (cleaner for poster)
    ax.tick_params(
        axis="x",
        which="both",
        bottom=True,
        top=False,
        labelbottom=True,
        labeltop=False,
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=True,
        right=False,
        labelleft=True,
        labelright=False,
    )

    # Axis labels (matching temperature map)
    ax.set_xlabel("Longitude", fontsize=13)
    ax.set_ylabel("Latitude", fontsize=13)

    # Equal aspect so degrees look proportional (no stretching)
    ax.set_aspect("equal", adjustable="box")


def add_north_arrow(ax: plt.Axes, x: float = 0.92, y: float = 0.10, length: float = 0.08) -> None:
    """
    Draw a simple north arrow in axes coordinates.

    Parameters
    ----------
    x, y : float
        Base position of arrow in axes fraction (0–1).
    length : float
        Arrow length in axes fraction.
    """
    # Arrow shaft
    ax.annotate(
        "",
        xy=(x, y + length),
        xytext=(x, y),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="wedge,tail_width=0.6",
            facecolor="k",
            edgecolor="k",
        ),
        zorder=5,
    )

    # 'N' label just above the arrow tip
    ax.text(
        x,
        y + length + 0.005,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12,
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Data loading functions
# ---------------------------------------------------------------------------

def load_precipitation_points(csv_path: str) -> gpd.GeoDataFrame:
    """
    Load daily station precipitation and compute annual totals per station.

    Input CSV is expected to have at least:
        ['station', 'name', 'lat', 'lon', 'date', 'prcp_mm']

    Returns
    -------
    GeoDataFrame with columns:
        ['station', 'name', 'lat', 'lon', 'prcp_annual_mm', 'geometry']
    where prcp_annual_mm is annual precipitation in millimeters.
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])

    # Sum precipitation over the entire year per station
    annual = (
        df.groupby(["station", "name", "lat", "lon"], as_index=False)["prcp_mm"]
          .sum()
          .rename(columns={"prcp_mm": "prcp_annual_mm"})
    )

    # Convert to GeoDataFrame (WGS84)
    pts = gpd.GeoDataFrame(
        annual,
        geometry=gpd.points_from_xy(annual["lon"], annual["lat"]),
        crs="EPSG:4326",
    )

    return pts


def load_coastline_union(coast_path: str):
    """
    Load high-resolution coastline and build a single polygon
    including Puerto Rico and nearby islands.

    Returns
    -------
    coast_union : shapely geometry in EPSG:4326
    coast_union_proj : same geometry in METRIC_CRS (for clipping)
    """
    # Read full GSHHS coastline and keep as WGS84
    coast_all = gpd.read_file(coast_path).to_crs("EPSG:4326")

    # Expanded bounding box to ensure Mona, Vieques, Culebra are included
    bbox_geom = box(-68.8, 17.0, -64.5, 19.2)
    pr_bbox = gpd.GeoDataFrame(geometry=[bbox_geom], crs="EPSG:4326")

    # Clip global coastline to this bounding box
    coast_crop = gpd.overlay(coast_all, pr_bbox, how="intersection")

    # Work in metric CRS for robust geometry operations
    coast_proj = coast_crop.to_crs(METRIC_CRS)

    # Keep polygons only
    coast_polys = coast_proj[coast_proj.geometry.type.isin(["Polygon", "MultiPolygon"])]

    # Merge into a single geometry (union of all pieces)
    coast_union_proj = unary_union(coast_polys.geometry)

    # Transform back to geographic coordinates for plotting
    coast_union = (
        gpd.GeoSeries([coast_union_proj], crs=METRIC_CRS)
        .to_crs("EPSG:4326")
        .iloc[0]
    )

    return coast_union, coast_union_proj  # 4326 + metric version for clipping


def load_municipalities(muni_path: str, coast_union_proj) -> gpd.GeoDataFrame:
    """
    Load the 78 municipios from TIGER/Line and clip them to the coastline union.

    Returns
    -------
    GeoDataFrame in EPSG:4326 with municipal boundaries.
    """
    muni_all = gpd.read_file(muni_path)

    # Puerto Rico is state FIPS 72
    muni_pr = muni_all[muni_all["STATEFP"] == "72"].copy()

    # Clip in metric CRS, then back to WGS84
    muni_clip = gpd.clip(muni_pr.to_crs(METRIC_CRS), coast_union_proj).to_crs("EPSG:4326")

    return muni_clip


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def create_figure() -> tuple[plt.Figure, plt.Axes]:
    """
    Create the base figure and axes.

    The figure size matches the temperature map so both
    can sit side-by-side on a poster.
    """
    fig, ax = plt.subplots(figsize=(12, 5))  # width, height in inches
    return fig, ax


def plot_base_map(ax: plt.Axes, coast_union, muni_clip: gpd.GeoDataFrame) -> None:
    """
    Plot coastline and municipal boundaries.
    """
    # Coastline outline
    gpd.GeoSeries(coast_union, crs="EPSG:4326").plot(
        ax=ax,
        facecolor="none",
        edgecolor="0.5",
        linewidth=0.8,
        zorder=1,
    )

    # Municipal boundaries (thin light lines)
    muni_clip.boundary.plot(
        ax=ax,
        color="0.75",
        linewidth=0.4,
        zorder=2,
    )


def plot_precipitation_points(ax: plt.Axes, pts: gpd.GeoDataFrame):
    """
    Plot station markers colored by annual precipitation.

    Returns
    -------
    scatter : PathCollection (mappable) used for the colorbar.
    """
    # Color stretch for the stations
    vmin = pts["prcp_annual_mm"].min()
    vmax = pts["prcp_annual_mm"].max()

    scatter = ax.scatter(
        pts["lon"],
        pts["lat"],
        c=pts["prcp_annual_mm"],
        cmap="Blues",     # sequential colormap appropriate for precipitation
        vmin=vmin,
        vmax=vmax,
        s=45,             # marker size (matching temperature map)
        edgecolors="k",
        linewidths=0.3,
        zorder=3,
    )

    return scatter


def add_precip_colorbar(fig: plt.Figure, ax: plt.Axes, mappable) -> None:
    """
    Add a vertical colorbar that matches the full height of the map axes.

    This uses the same append_axes approach as the temperature map so
    the colorbars line up nicely between figures.
    """
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.03)

    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Annual precipitation (mm)", fontsize=12)


# ---------------------------------------------------------------------------
# Main plotting routine
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Full workflow:
    1. Load precipitation stations and compute annual totals.
    2. Load coastline and municipios.
    3. Create a wide figure ready for use in a poster.
    4. Apply cartographic styling and save as high-resolution PNG.
    """
    # ----------------- Load data ----------------- #
    pts = load_precipitation_points(CSV)
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)

    # ----------------- Build figure ----------------- #
    fig, ax = create_figure()

    # Background layers: coastline + municipios
    plot_base_map(ax, coast_union, muni_clip)

    # Precipitation stations
    scatter = plot_precipitation_points(ax, pts)

    # Colorbar (single, vertical, poster style)
    add_precip_colorbar(fig, ax, scatter)

    # Cartographic styling + north arrow
    style_axes(ax)
    add_north_arrow(ax)

    # Poster-style title (parallel to temperature map)
    ax.set_title("Annual Precipitation (mm) — Puerto Rico, 2020", fontsize=15)

    # Tight layout, leaving a little room for title and colorbar
    plt.tight_layout()

    # High-resolution output for printing
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Saved poster map to: {OUT_PNG}")


if __name__ == "__main__":
    main()
