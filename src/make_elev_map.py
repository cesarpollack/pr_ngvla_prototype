#!/usr/bin/env python3
"""
make_elev_map.py

Poster-ready elevation map of Puerto Rico with all GHCND stations.

- Reads a DEM GeoTIFF (e.g. SRTM / Copernicus) for Puerto Rico.
- Overlays coastline and 78 municipios with the same style as make_temp_map.py.
- Plots ALL GHCND stations as simple black markers (no color scale).
- Uses the same axis formatting, north arrow, and colorbar style as the
  mean annual temperature map, so both figures are visually consistent
  for the poster.
"""

import os

import matplotlib
matplotlib.use("Agg")  # render to file only (no GUI required)

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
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

# Inputs
DEM = "data/external/dem/pr_dem_30m.tif"
COAST = "data/external/noaa_pr_coastline/GSHHS_shp/h/GSHHS_h_L1.shp"
MUNI = "data/external/puerto_rico_counties/tl_2024_us_county/tl_2024_us_county.shp"
STATIONS_CSV = (
    "data/raw/noaa/stations/"
    "stations_GHCND_BBOX_17.50_-68.00_18.55_-65.00_2020-01-01_2020-12-31.csv"
)

# Output figure
OUT_PNG = "outputs/maps/elev_map_pr.png"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

# Geographic extent (in degrees) for PR + Mona + Vieques + Culebra
X_LIM = (-68.0, -65.2)   # longitude (W is negative)
Y_LIM = (17.8, 18.6)     # latitude


# ---------------------------------------------------------------------------
# Degree–minute tick formatters (same as make_temp_map.py)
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
# Cartographic style helpers (copiado del mapa de temperatura)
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

    Parameters
    ----------
    x, y : float
        Base position of arrow in axes fraction (0–1).
    length : float
        Arrow length in axes fraction.
    """
    ax.annotate(
        "",
        xy=(x, y + length),
        xytext=(x, y),
        xycoords="axes fraction",
        arrowprops=dict(
            arrowstyle="wedge,tail_width=0.6", facecolor="k", edgecolor="k"
        ),
        zorder=5,
    )

    ax.text(
        x,
        y + length + 0.005,   # slightly above the arrow tip
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12,
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_dem(path: str):
    """
    Load DEM from GeoTIFF.

    Returns
    -------
    elev : 2D numpy array of elevation (m) with NaNs for nodata/sea.
    extent : [lon_min, lon_max, lat_min, lat_max] for imshow.
    """
    with rasterio.open(path) as src:
        elev = src.read(1).astype("float32")
        # Mask nodata and non-positive values (sea level and below)
        if src.nodata is not None:
            elev[elev == src.nodata] = np.nan
        elev[elev <= 0] = np.nan

        dem_bounds = src.bounds
        dem_crs = src.crs

    if dem_crs is None or str(dem_crs).upper() != "EPSG:4326":
        print(
            f"WARNING: DEM CRS is {dem_crs}, not EPSG:4326. "
            "Map will still plot, but axes may not be exact degrees."
        )

    extent = [dem_bounds.left, dem_bounds.right,
              dem_bounds.bottom, dem_bounds.top]

    return elev, extent


def load_coastline_union(coast_path: str):
    """
    Load high-resolution coastline and build a single polygon
    including Puerto Rico and nearby islands.

    Returns
    -------
    coast_union : shapely geometry in EPSG:4326
    coast_union_proj : same geometry in METRIC_CRS
    """
    coast_all = gpd.read_file(coast_path).to_crs("EPSG:4326")

    # Expanded bounding box to ensure Mona, Vieques, Culebra are included
    bbox_geom = box(-68.8, 17.0, -64.5, 19.2)
    pr_bbox = gpd.GeoDataFrame(geometry=[bbox_geom], crs="EPSG:4326")

    # Clip global coastline to this bounding box
    coast_crop = gpd.overlay(coast_all, pr_bbox, how="intersection")

    # Work in metric CRS for robust geometry operations
    coast_proj = coast_crop.to_crs(METRIC_CRS)

    coast_polys = coast_proj[coast_proj.geometry.type.isin(["Polygon", "MultiPolygon"])]
    coast_union_proj = unary_union(coast_polys.geometry)

    # Back to geographic coordinates for plotting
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

    muni_clip = gpd.clip(
        muni_pr.to_crs(METRIC_CRS), coast_union_proj
    ).to_crs("EPSG:4326")

    return muni_clip


def load_stations(path: str) -> gpd.GeoDataFrame:
    """
    Load ALL GHCND stations from the stations CSV.

    The CSV is created by get_stations_pr.sh and is assumed to contain:
    id,name,latitude,longitude,elevation,mindate,maxdate

    Returns
    -------
    GeoDataFrame with columns:
        ['station', 'name', 'lat', 'lon', 'geometry']
    """
    df = pd.read_csv(path)

    # Normalize column names just in case
    df.columns = [c.strip().lower() for c in df.columns]

    required = {"id", "name", "latitude", "longitude"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns in stations CSV: {sorted(missing)}. "
            f"Available: {sorted(df.columns)}"
        )

    df = df.rename(
        columns={
            "id": "station",
            "latitude": "lat",
            "longitude": "lon",
        }
    )

    # One row per station
    df = df[["station", "name", "lat", "lon"]].drop_duplicates()

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs="EPSG:4326",
    )

    return gdf


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def create_figure() -> tuple[plt.Figure, plt.Axes]:
    """Create a wide figure similar to the temperature map."""
    fig, ax = plt.subplots(figsize=(12, 5))
    return fig, ax


def plot_base_map(ax: plt.Axes, coast_union, muni_clip: gpd.GeoDataFrame) -> None:
    """Plot coastline and municipal boundaries."""
    # Coastline outline
    gpd.GeoSeries(coast_union, crs="EPSG:4326").plot(
        ax=ax,
        facecolor="none",
        edgecolor="0.5",
        linewidth=0.8,
        zorder=1,
    )

    # Municipal boundaries
    muni_clip.boundary.plot(
        ax=ax,
        color="0.75",
        linewidth=0.4,
        zorder=2,
    )


def plot_dem_background(ax: plt.Axes, elev, extent):
    """
    Plot the DEM as a shaded background.

    Returns
    -------
    im : mappable used for the colorbar.
    """
    im = ax.imshow(
        elev,
        extent=extent,
        origin="upper",
        cmap="terrain",   # classic elevation palette
        vmin=0,
        zorder=0,
    )
    return im


def plot_station_points(ax: plt.Axes, stations: gpd.GeoDataFrame) -> None:
    """
    Plot ALL station locations as simple black markers (no colorbar).
    """
    ax.scatter(
        stations["lon"],
        stations["lat"],
        s=25,
        facecolors="k",
        edgecolors="none",
        zorder=3,
    )


def add_elevation_colorbar(fig: plt.Figure, ax: plt.Axes, mappable) -> None:
    """
    Add a vertical colorbar that matches the full height of the map axes,
    using the same style as the temperature map.
    """
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.03)

    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Elevation (m)", fontsize=12)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Full workflow for the elevation poster figure:
    1. Load DEM.
    2. Load coastline + municipios.
    3. Load ALL GHCND stations.
    4. Plot DEM, boundaries, and stations.
    5. Apply cartographic style identical to make_temp_map.py.
    """
    # ---- Load data ----
    elev, extent = load_dem(DEM)
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)
    stations = load_stations(STATIONS_CSV)

    # ---- Build figure ----
    fig, ax = create_figure()

    # Background layers
    im = plot_dem_background(ax, elev, extent)
    plot_base_map(ax, coast_union, muni_clip)

    # Station points (all 89)
    plot_station_points(ax, stations)

    # Colorbar
    add_elevation_colorbar(fig, ax, im)

    # Style + north arrow + title
    style_axes(ax)
    add_north_arrow(ax)
    ax.set_title("Elevation and Station Locations — Puerto Rico", fontsize=15)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Saved poster elevation map to: {OUT_PNG}")


if __name__ == "__main__":
    main()
