#!/usr/bin/env python3
"""
make_era5_land_wind_map.py

Poster-ready map of annual mean 10 m wind speed over Puerto Rico
from ERA5-Land *daily* statistics.

Input
-----
- NetCDF:
    data/processed/era5_land/wind/era5_land_wind10m_pr_2020_annual.nc

  This file is expected to contain:
    - variable: "annual_mean_wind10m"  [m/s]
    - coordinates: "latitude", "longitude"

- Coastline shapefile (GSHHS or similar)
- Municipio (county) shapefile (TIGER/Line)

Output
------
- PNG figure:
    outputs/maps/era5_land_wind10m_pr_2020_annual.png

The goal is to keep the visual style consistent with make_temp_map.py:
- same geographic extent
- similar axis labels, tick formatting, and colorbar placement
"""

from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")  # render to file without GUI
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import numpy as np
import xarray as xr
from shapely.geometry import box
from shapely.ops import unary_union
from mpl_toolkits.axes_grid1 import make_axes_locatable


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

YEAR = 2020

# Processed ERA5-Land annual mean wind file (output from your processing script)
NC_ANNUAL = Path(f"data/processed/era5_land/wind/era5_land_wind10m_pr_{YEAR}_annual.nc")

# Coastline shapefile (adjust if your path is slightly different)
COAST_SHP = Path("data/external/noaa_pr_coastline/GSHHS_shp/h/GSHHS_h_L1.shp")

# Municipio / county shapefile (TIGER/Line for US counties)
MUNI_SHP = Path("data/external/puerto_rico_counties/tl_2024_us_county/tl_2024_us_county.shp")

# Output figure path
OUT_FIG = Path(f"outputs/maps/era5_land_wind10m_pr_{YEAR}_annual.png")
OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

# Geographic extent (same as other poster maps)
X_LIM = (-68.0, -65.2)   # longitude
Y_LIM = (17.8, 18.6)     # latitude

# Metric CRS for clipping operations (UTM 20N works well for Puerto Rico)
METRIC_CRS = "EPSG:32620"


# ---------------------------------------------------------------------------
# Tick formatters for degrees with hemisphere labels (same style as temp map)
# ---------------------------------------------------------------------------

def _degmin_formatter(value: float, hemi_positive: str, hemi_negative: str) -> str:
    """
    Convert decimal degrees into D°MM'H with hemisphere.

    Example:
        -66.5 -> "66°30'W"
    """
    hemi = hemi_positive if value >= 0 else hemi_negative
    v = abs(value)
    deg = int(v)
    minutes = int(round((v - deg) * 60))

    # Handle rounding edge case (e.g. 17.9999 -> 18°00')
    if minutes == 60:
        deg += 1
        minutes = 0

    return f"{deg}°{minutes:02d}'{hemi}"


def lon_formatter(x, pos):
    return _degmin_formatter(x, "E", "W")


def lat_formatter(y, pos):
    return _degmin_formatter(y, "N", "S")


# ---------------------------------------------------------------------------
# Styling helpers (match your poster style)
# ---------------------------------------------------------------------------

def style_axes(ax: plt.Axes) -> None:
    """
    Apply consistent cartographic styling:
    - fixed map extent
    - tick spacing and custom formatters
    - labels and aspect ratio
    """
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)

    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    ax.xaxis.set_major_formatter(FuncFormatter(lon_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_formatter))

    # Ticks only on left/bottom for a cleaner poster look
    ax.tick_params(axis="x", which="both", bottom=True, top=False,
                   labelbottom=True, labeltop=False)
    ax.tick_params(axis="y", which="both", left=True, right=False,
                   labelleft=True, labelright=False)

    ax.set_xlabel("Longitude", fontsize=13)
    ax.set_ylabel("Latitude", fontsize=13)

    ax.set_aspect("equal", adjustable="box")


def add_north_arrow(ax: plt.Axes,
                    x: float = 0.92,
                    y: float = 0.10,
                    length: float = 0.08) -> None:
    """
    Add a simple north arrow in axes coordinates.
    """
    ax.annotate(
        "",
        xy=(x, y + length),
        xytext=(x, y),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="wedge,tail_width=0.6",
                        facecolor="k", edgecolor="k"),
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
# Data loading
# ---------------------------------------------------------------------------

def load_annual_wind_field(nc_path: Path) -> xr.DataArray:
    """
    Load the 10 m wind speed field from ERA5-Land and ensure
    we return a 2D field (lat, lon) with no extra dimensions.

    If the variable still has any non-spatial dimensions
    (e.g. 'time', 'day'), we average over them.
    """
    ds = xr.open_dataset(nc_path)

    # Try expected name first
    if "annual_mean_wind10m" in ds.data_vars:
        wind_da = ds["annual_mean_wind10m"]
    else:
        # Fallback: use first data variable
        var_name = list(ds.data_vars)[0]
        print(f"[WARN] 'annual_mean_wind10m' not found, using '{var_name}' instead.")
        wind_da = ds[var_name]

    # Normalize spatial coord names early
    if "latitude" in wind_da.coords:
        wind_da = wind_da.rename({"latitude": "lat", "longitude": "lon"})

    # Collapse any non-spatial dimensions (e.g. 'time', 'day')
    non_spatial_dims = [d for d in wind_da.dims if d not in ("lat", "lon")]
    if non_spatial_dims:
        print(f"[INFO] Collapsing over non-spatial dims {non_spatial_dims} (taking mean).")
        wind_da = wind_da.mean(dim=non_spatial_dims, skipna=True)

    return wind_da




def load_coastline_union(coast_path: Path):
    """
    Load coastline and construct a single polygon union covering PR + nearby islands.

    Returns
    -------
    coast_union : shapely geometry in EPSG:4326
    coast_union_proj : same geometry in METRIC_CRS
    """
    coast = gpd.read_file(coast_path).to_crs("EPSG:4326")

    # Bounding box a bit larger than PR to cut out unnecessary global geometry
    bbox_geom = box(-68.8, 17.0, -64.5, 19.2)
    bbox_gdf = gpd.GeoDataFrame(geometry=[bbox_geom], crs="EPSG:4326")

    coast_clip = gpd.overlay(coast, bbox_gdf, how="intersection")
    coast_proj = coast_clip.to_crs(METRIC_CRS)

    # Only polygons / multipolygons
    coast_polys = coast_proj[coast_proj.geometry.type.isin(["Polygon", "MultiPolygon"])]

    coast_union_proj = unary_union(coast_polys.geometry)

    coast_union = (
        gpd.GeoSeries([coast_union_proj], crs=METRIC_CRS)
        .to_crs("EPSG:4326")
        .iloc[0]
    )

    return coast_union, coast_union_proj


def load_municipios(muni_path: Path, coast_union_proj) -> gpd.GeoDataFrame:
    """
    Load Puerto Rico municipios and clip to the coastline union.

    Returns
    -------
    muni_clip : GeoDataFrame in EPSG:4326
    """
    muni_all = gpd.read_file(muni_path)

    # Puerto Rico has state FIPS code 72
    muni_pr = muni_all[muni_all["STATEFP"] == "72"].copy()

    muni_clip = gpd.clip(muni_pr.to_crs(METRIC_CRS), coast_union_proj).to_crs("EPSG:4326")

    return muni_clip


# ---------------------------------------------------------------------------
# Plotting functions
# ---------------------------------------------------------------------------

def create_figure():
    """
    Create base figure/axes for a wide poster layout.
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


def plot_wind_raster(ax: plt.Axes, wind_da: xr.DataArray):
    """
    Plot the mean wind speed as a raster (pcolormesh).

    Returns
    -------
    mappable : QuadMesh
        The mappable used for the colorbar.
    """
    lon = wind_da["lon"].values
    lat = wind_da["lat"].values
    data = wind_da.values

    lon2d, lat2d = np.meshgrid(lon, lat)

    # Use only finite values to define vmin/vmax
    finite = np.isfinite(data)
    if not finite.any():
        raise ValueError("Wind data is all-NaN; check input NetCDF and area.")

    vmin = float(np.nanpercentile(data[finite], 5))
    vmax = float(np.nanpercentile(data[finite], 95))

    m = ax.pcolormesh(
        lon2d,
        lat2d,
        data,
        cmap="viridis",
        shading="auto",
        vmin=vmin,
        vmax=vmax,
        zorder=0,
    )

    return m


def add_colorbar(fig: plt.Figure, ax: plt.Axes, mappable) -> None:
    """
    Add a vertical colorbar aligned with the map height.
    """
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.03)

    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Annual mean 10 m wind speed (m/s)", fontsize=12)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Full workflow:
        1. Load annual mean wind field from NetCDF.
        2. Load / clip coastline + municipios.
        3. Plot raster wind field with overlays.
        4. Apply styling and save poster-ready PNG.
    """
    print(f"[INFO] Loading annual wind field from {NC_ANNUAL} ...")
    wind_da = load_annual_wind_field(NC_ANNUAL)

    print(f"[INFO] Loading coastline from {COAST_SHP} ...")
    coast_union, coast_union_proj = load_coastline_union(COAST_SHP)

    print(f"[INFO] Loading municipios from {MUNI_SHP} ...")
    muni_clip = load_municipios(MUNI_SHP, coast_union_proj)

    print("[INFO] Creating figure ...")
    fig, ax = create_figure()

    print("[INFO] Plotting base map (coastline + municipios) ...")
    plot_base_map(ax, coast_union, muni_clip)

    print("[INFO] Plotting ERA5-Land annual wind raster ...")
    mappable = plot_wind_raster(ax, wind_da)

    print("[INFO] Adding colorbar and styling ...")
    add_colorbar(fig, ax, mappable)
    style_axes(ax)
    add_north_arrow(ax)

    ax.set_title(
        f"Annual Mean 10 m Wind Speed (m/s) — ERA5-Land, {YEAR}",
        fontsize=15,
    )

    plt.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)

    print(f"[DONE] Saved poster map to: {OUT_FIG}")


if __name__ == "__main__":
    main()
