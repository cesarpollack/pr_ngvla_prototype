#!/usr/bin/env python3
"""
make_wind_map.py

Poster-ready map of mean annual wind speed (AWND) over Puerto Rico.

- Reads daily_pr_2020_wind.csv (output from pr_ngvla_wind_cli.py)
- Computes mean annual AWND per station (m/s)
- Plots station markers colored by mean wind speed
- Shows coastline (including Mona, Vieques, Culebra) and 78 municipios

Style is matched to make_temp_map.py so all poster maps look consistent.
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

# Metric CRS for geometric operations (UTM 20N, suitable for Puerto Rico)
METRIC_CRS = "EPSG:32620"

# Input data
CSV_WIND = "data/processed/daily_pr_2020_wind.csv"
COAST    = "data/external/noaa_pr_coastline/GSHHS_shp/h/GSHHS_h_L1.shp"  # high-res shoreline
MUNI     = "data/external/puerto_rico_counties/tl_2024_us_county/tl_2024_us_county.shp"

# Output figure
OUT_PNG = "outputs/maps/wind_scatter_2020_poster.png"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

# Geographic extent (in degrees) for PR + Mona + Vieques + Culebra
X_LIM = (-68.0, -65.2)   # longitude (W is negative)
Y_LIM = (17.8, 18.6)     # latitude


# ---------------------------------------------------------------------------
# Helper formatters for degree-minute labels
# (identical to make_temp_map.py for style consistency)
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
# Cartographic style helpers (same as temperature map)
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

    # Axis labels
    ax.set_xlabel("Longitude", fontsize=13)
    ax.set_ylabel("Latitude", fontsize=13)

    # Equal aspect so degrees look proportional (no stretching)
    ax.set_aspect("equal", adjustable="box")


def add_north_arrow(ax: plt.Axes, x: float = 0.92, y: float = 0.10, length: float = 0.08) -> None:
    """
    Draw a simple north arrow in axes coordinates.
    """
    ax.annotate(
        "",
        xy=(x, y + length),
        xytext=(x, y),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="wedge,tail_width=0.6", facecolor="k", edgecolor="k"),
        zorder=5,
    )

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

def load_wind_points(csv_path: str) -> gpd.GeoDataFrame:
    """
    Load daily station wind data and compute the mean annual AWND per station.

    Input CSV must have columns at least:
        station, lat, lon, date, awnd_ms

    Returns
    -------
    GeoDataFrame with columns:
        ['station', 'lat', 'lon', 'wmean_ms', 'geometry']
    where wmean_ms is mean annual wind speed in m/s.
    """
    df = pd.read_csv(csv_path)

    # Mean annual wind speed per station
    mean_df = (
        df.groupby(["station", "lat", "lon"], as_index=False)["awnd_ms"]
        .mean()
        .rename(columns={"awnd_ms": "wmean_ms"})
    )

    pts = gpd.GeoDataFrame(
        mean_df,
        geometry=gpd.points_from_xy(mean_df["lon"], mean_df["lat"]),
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

    # Merge into a single geometry
    coast_union_proj = unary_union(coast_polys.geometry)

    # Back to geographic
    coast_union = (
        gpd.GeoSeries([coast_union_proj], crs=METRIC_CRS)
        .to_crs("EPSG:4326")
        .iloc[0]
    )

    return coast_union, coast_union_proj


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

    muni_clip = gpd.clip(muni_pr.to_crs(METRIC_CRS), coast_union_proj).to_crs("EPSG:4326")

    return muni_clip


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def create_figure() -> tuple[plt.Figure, plt.Axes]:
    """
    Create the base figure and axes.

    Same size as temperature map for poster consistency.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    return fig, ax


def plot_base_map(ax: plt.Axes, coast_union, muni_clip: gpd.GeoDataFrame) -> None:
    """
    Plot coastline and municipal boundaries.
    """
    gpd.GeoSeries(coast_union, crs="EPSG:4326").plot(
        ax=ax,
        facecolor="none",
        edgecolor="0.5",
        linewidth=0.8,
        zorder=1,
    )

    muni_clip.boundary.plot(
        ax=ax,
        color="0.75",
        linewidth=0.4,
        zorder=2,
    )


def plot_wind_points(ax: plt.Axes, pts: gpd.GeoDataFrame):
    """
    Plot station markers colored by mean annual wind speed.

    Returns
    -------
    scatter : PathCollection (mappable) used for the colorbar.
    """
    vmin = pts["wmean_ms"].min()
    vmax = pts["wmean_ms"].max()

    scatter = ax.scatter(
        pts["lon"],
        pts["lat"],
        c=pts["wmean_ms"],
        cmap="viridis",   # different variable, but same style structure
        vmin=vmin,
        vmax=vmax,
        s=45,
        edgecolors="k",
        linewidths=0.3,
        zorder=3,
    )

    return scatter


def add_wind_colorbar(fig: plt.Figure, ax: plt.Axes, mappable) -> None:
    """
    Add a vertical colorbar that matches the full height of the map axes.
    Same layout as temperature map.
    """
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.03)

    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Mean annual wind speed (m/s)", fontsize=12)


# ---------------------------------------------------------------------------
# Main plotting routine
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Full workflow:
    1. Load wind stations and compute mean annual AWND.
    2. Load coastline and municipios.
    3. Create a wide figure ready for use in a poster.
    4. Apply cartographic styling and save as high-resolution PNG.
    """
    pts = load_wind_points(CSV_WIND)
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)

    fig, ax = create_figure()

    plot_base_map(ax, coast_union, muni_clip)

    scatter = plot_wind_points(ax, pts)

    add_wind_colorbar(fig, ax, scatter)

    style_axes(ax)
    add_north_arrow(ax)

    ax.set_title("Mean Annual Wind Speed (m/s) — Puerto Rico, 2020", fontsize=15)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Saved poster map to: {OUT_PNG}")


if __name__ == "__main__":
    main()
