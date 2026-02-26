#!/usr/bin/env python3
"""
make_suitability_map.py

Preliminary site-suitability map for ngVLA in Puerto Rico (2020).

- Uses DEM (elevation), annual precipitation, annual mean wind speed,
  and temperature variability to build a simple suitability index.
- Follows the same cartographic style as make_elev_map.py / make_temp_map.py.
- Uses ERA5-Land daily 10 m wind in 12 monthly ZIP files
  (same structure as plot_regional_monthly_wind_era5.py).
- Additionally computes mean suitability per municipio and writes a CSV
  table for use in the poster/report.

This is a *screening-level* analysis: simple, stable indicators only.
"""

from __future__ import annotations

import os
import math
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import rasterio
from rasterio.features import rasterize
import matplotlib
matplotlib.use("Agg")  # render to file only
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from shapely.geometry import box
from shapely.ops import unary_union
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.interpolate import griddata


# ---------------------------------------------------------------------------
# Paths & configuration
# ---------------------------------------------------------------------------

# Metric CRS for geometric operations (UTM 20N, suitable for Puerto Rico)
METRIC_CRS = "EPSG:32620"

# DEM
DEM = "data/external/dem/pr_dem_30m.tif"

# Coastline & municipios (same as make_elev_map.py)
COAST = "data/external/noaa_pr_coastline/GSHHS_shp/h/GSHHS_h_L1.shp"
MUNI = "data/external/puerto_rico_counties/tl_2024_us_county/tl_2024_us_county.shp"

# Daily station-based data
DAILY_PRCP_CSV = "data/processed/daily_prcp_pr.csv"
DAILY_TEMP_CSV = "data/processed/daily_temps_pr.csv"

# ERA5-Land daily wind ZIPs (same structure as plot_regional_monthly_wind_era5.py)
TARGET_YEAR = 2020
ERA5_DAILY_ZIP_DIR = Path("data") / "raw" / "era5_land" / "daily_wind"
ERA5_ZIP_TEMPLATE = "era5_land_daily_wind10m_pr_{year}_{month:02d}.zip"

# Outputs
OUT_PNG = "outputs/maps/suitability_map_pr_2020.png"
OUT_TABLE = "outputs/tables/municipal_suitability_2020.csv"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
os.makedirs(os.path.dirname(OUT_TABLE), exist_ok=True)

# Geographic extent (degrees) to match other maps
X_LIM = (-68.0, -65.2)   # longitude
Y_LIM = (17.8, 18.6)     # latitude

# Weights for suitability index (must sum ~1)
W_ELEV = 0.30        # higher elevation = better
W_PRCP = 0.30        # lower precipitation = better
W_WIND = 0.25        # lower mean wind speed = better
W_TVAR = 0.15        # lower temp variability = better


# ---------------------------------------------------------------------------
# Degree–minute tick formatters (same as make_elev_map.py)
# ---------------------------------------------------------------------------

def _degmin_formatter(value: float, hemi_positive: str, hemi_negative: str) -> str:
    """
    Convert decimal degrees into D°MM'H string with hemisphere.
    Example: -66.5 -> 66°30'W
    """
    hemi = hemi_positive if value >= 0 else hemi_negative
    v = abs(value)
    deg = int(v)
    minutes = int(round((v - deg) * 60))

    if minutes == 60:
        deg += 1
        minutes = 0

    return f"{deg}°{minutes:02d}'{hemi}"


def lon_formatter(x, pos):
    return _degmin_formatter(x, hemi_positive="E", hemi_negative="W")


def lat_formatter(y, pos):
    return _degmin_formatter(y, hemi_positive="N", hemi_negative="S")


# ---------------------------------------------------------------------------
# Cartographic styling helpers
# ---------------------------------------------------------------------------

def style_axes(ax: plt.Axes) -> None:
    """Apply consistent map style (same as temp/elev maps)."""
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)

    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    ax.xaxis.set_major_formatter(FuncFormatter(lon_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_formatter))

    ax.tick_params(axis="x", which="both", bottom=True, top=False,
                   labelbottom=True, labeltop=False)
    ax.tick_params(axis="y", which="both", left=True, right=False,
                   labelleft=True, labelright=False)

    ax.set_xlabel("Longitude", fontsize=13)
    ax.set_ylabel("Latitude", fontsize=13)
    ax.set_aspect("equal", adjustable="box")


def add_north_arrow(ax: plt.Axes, x: float = 0.92, y: float = 0.10,
                    length: float = 0.08) -> None:
    """Simple north arrow in axes coordinates."""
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
# Loaders for DEM & vector data
# ---------------------------------------------------------------------------

def load_dem(path: str):
    """
    Load DEM from GeoTIFF.

    Returns
    -------
    dem : 2D float32 array (m), NaN for sea / nodata
    extent : [lon_min, lon_max, lat_min, lat_max]
    transform : affine transform
    """
    with rasterio.open(path) as src:
        dem = src.read(1).astype("float32")
        if src.nodata is not None:
            dem[dem == src.nodata] = np.nan
        dem[dem <= 0] = np.nan  # sea level and below
        bounds = src.bounds
        transform = src.transform
        crs = src.crs

    if crs is None or str(crs).upper() != "EPSG:4326":
        print(f"WARNING: DEM CRS is {crs}, expected EPSG:4326 (lat/lon).")

    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    return dem, extent, transform


def load_coastline_union(coast_path: str):
    """
    Load high-res coastline and create a single geometry (PR + islands).

    Returns
    -------
    coast_union : shapely geometry in EPSG:4326
    coast_union_proj : same geometry in METRIC_CRS
    """
    coast_all = gpd.read_file(coast_path).to_crs("EPSG:4326")

    bbox_geom = box(-68.8, 17.0, -64.5, 19.2)
    pr_bbox = gpd.GeoDataFrame(geometry=[bbox_geom], crs="EPSG:4326")

    coast_crop = gpd.overlay(coast_all, pr_bbox, how="intersection")

    coast_proj = coast_crop.to_crs(METRIC_CRS)
    coast_polys = coast_proj[coast_proj.geometry.type.isin(["Polygon", "MultiPolygon"])]
    coast_union_proj = unary_union(coast_polys.geometry)

    coast_union = (
        gpd.GeoSeries([coast_union_proj], crs=METRIC_CRS)
        .to_crs("EPSG:4326")
        .iloc[0]
    )

    return coast_union, coast_union_proj


def load_municipalities(muni_path: str, coast_union_proj) -> gpd.GeoDataFrame:
    """Load 78 municipios (STATEFP=72) and clip to coastline union."""
    muni_all = gpd.read_file(muni_path)
    muni_pr = muni_all[muni_all["STATEFP"] == "72"].copy()

    muni_clip = gpd.clip(
        muni_pr.to_crs(METRIC_CRS), coast_union_proj
    ).to_crs("EPSG:4326")

    return muni_clip


# ---------------------------------------------------------------------------
# Load & aggregate station-based precip and temp
# ---------------------------------------------------------------------------

def load_annual_station_precip(path: str, year: int = 2020) -> pd.DataFrame:
    """
    Load daily precipitation and compute annual sum per station.

    Expected columns:
      station, name, lat, lon, date, prcp_mm
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df["year"] = df["date"].dt.year
    df = df[df["year"] == year].copy()

    grouped = df.groupby("station", as_index=False).agg({
        "name": "first",
        "lat": "first",
        "lon": "first",
        "prcp_mm": "sum",
    })

    grouped.rename(columns={"prcp_mm": "prcp_annual_mm"}, inplace=True)
    return grouped


def load_annual_station_temp(path: str, year: int = 2020) -> pd.DataFrame:
    """
    Load daily temperature and compute:
      - annual mean of tmean_c (or tavg_c)
      - standard deviation as a measure of variability.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df["year"] = df["date"].dt.year
    df = df[df["year"] == year].copy()

    temp_col = "tmean_c"
    if temp_col not in df.columns and "tavg_c" in df.columns:
        temp_col = "tavg_c"

    grouped = df.groupby("station", as_index=False).agg({
        "name": "first",
        "lat": "first",
        "lon": "first",
        temp_col: ["mean", "std"],
    })
    grouped.columns = ["station", "name", "lat", "lon",
                       "tmean_annual_c", "tmean_std_c"]

    return grouped


# ---------------------------------------------------------------------------
# ERA5-Land wind: from 12 monthly ZIPs -> annual mean speed field
# ---------------------------------------------------------------------------

def open_era5_month_wind_from_zip(zip_path: Path) -> xr.DataArray:
    """
    Open one ERA5-Land monthly ZIP and return daily 10 m wind speed:

        wind10m(time, lat, lon) in m/s.

    This logic mirrors plot_regional_monthly_wind_era5.py,
    but returns the full field instead of sampling at stations.
    """
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP file not found: {zip_path}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmpdir_path)

        nc_files = sorted(tmpdir_path.glob("*.nc"))
        if not nc_files:
            raise FileNotFoundError(
                f"No .nc files found inside extracted ZIP: {zip_path}"
            )

        ds = xr.open_mfdataset(nc_files, combine="by_coords")

        if "time" not in ds.coords:
            if "valid_time" in ds.coords:
                ds = ds.rename({"valid_time": "time"})
            else:
                raise KeyError(
                    f"No 'time' or 'valid_time' coordinate in {zip_path}.\n"
                    f"Available coords: {list(ds.coords)}"
                )

        if ("u10" not in ds.data_vars) or ("v10" not in ds.data_vars):
            raise KeyError(
                f"Variables 'u10' and/or 'v10' not found in NetCDF for {zip_path}.\n"
                f"Available vars: {list(ds.data_vars)}"
            )

        u10 = ds["u10"]
        v10 = ds["v10"]

        wind_speed = np.sqrt(u10 ** 2 + v10 ** 2)
        wind_speed.name = "wind10m"

        # Normalize dimension names to 'lat', 'lon' if needed
        rename_dims = {}
        if "latitude" in wind_speed.dims:
            rename_dims["latitude"] = "lat"
        if "longitude" in wind_speed.dims:
            rename_dims["longitude"] = "lon"
        if rename_dims:
            wind_speed = wind_speed.rename(rename_dims)

        wind_speed = wind_speed.transpose("time", "lat", "lon")

        return wind_speed


def load_annual_wind_speed_era5_from_zips(
    zip_dir: Path,
    zip_template: str,
    year: int,
) -> xr.DataArray:
    """
    Loop over the 12 monthly ERA5-Land ZIPs and compute the annual mean
    10 m wind speed field.

    Returns
    -------
    speed_mean_annual : DataArray (lat, lon) [m/s]
    """
    sum_speed = None
    nsteps_total = 0

    for month in range(1, 13):
        zip_name = zip_template.format(year=year, month=month)
        zip_path = zip_dir / zip_name
        print(f"[INFO] Reading ERA5-Land daily wind from: {zip_path}")
        wind_month = open_era5_month_wind_from_zip(zip_path)  # time, lat, lon

        month_sum = wind_month.sum(dim="time", skipna=True)
        nsteps = wind_month.sizes["time"]

        if sum_speed is None:
            sum_speed = month_sum
        else:
            sum_speed = sum_speed + month_sum

        nsteps_total += nsteps

    speed_mean_annual = sum_speed / nsteps_total
    speed_mean_annual.name = "wind10m_mean_annual"

    return speed_mean_annual


# ---------------------------------------------------------------------------
# Utility: normalization & interpolation
# ---------------------------------------------------------------------------

def normalize(array: np.ndarray) -> np.ndarray:
    """Min-max normalize array to [0,1], ignoring NaNs."""
    arr = np.array(array, dtype="float32")
    mask = np.isfinite(arr)
    if not np.any(mask):
        return np.full_like(arr, np.nan, dtype="float32")

    vmin = np.nanmin(arr[mask])
    vmax = np.nanmax(arr[mask])
    if math.isclose(vmin, vmax):
        return np.full_like(arr, 0.5, dtype="float32")

    out = (arr - vmin) / (vmax - vmin)
    out[~mask] = np.nan
    return out.astype("float32")


def build_dem_grid(extent, shape):
    """
    Build 2D lon/lat grid for DEM extent & shape.

    extent: [xmin, xmax, ymin, ymax]
    shape: (nrows, ncols)
    """
    xmin, xmax, ymin, ymax = extent
    nrows, ncols = shape

    xs = np.linspace(xmin, xmax, ncols)
    ys = np.linspace(ymax, ymin, nrows)  # top -> bottom
    lon_grid, lat_grid = np.meshgrid(xs, ys)
    return lon_grid, lat_grid


def interpolate_station_to_grid(df: pd.DataFrame, value_col: str,
                                lon_grid: np.ndarray,
                                lat_grid: np.ndarray,
                                method: str = "linear") -> np.ndarray:
    """
    Interpolate station values onto a regular lon/lat grid using griddata.

    If linear interpolation leaves NaNs, a second nearest-neighbor pass
    is used to fill gaps.
    """
    pts = np.column_stack([df["lon"].values, df["lat"].values])
    vals = df[value_col].values.astype("float64")

    grid = griddata(pts, vals, (lon_grid, lat_grid), method=method)
    if method != "nearest":
        nan_mask = np.isnan(grid)
        if np.any(nan_mask):
            grid_nn = griddata(pts, vals, (lon_grid, lat_grid),
                               method="nearest")
            grid[nan_mask] = grid_nn[nan_mask]

    return grid.astype("float32")


def interpolate_era5_to_dem_grid(speed_da: xr.DataArray,
                                 lon_grid: np.ndarray,
                                 lat_grid: np.ndarray) -> np.ndarray:
    """
    Interpolate ERA5 mean wind speed DataArray to DEM lon/lat grid.
    Assumes coordinates named 'lat' and 'lon'.
    """
    if "lat" not in speed_da.dims or "lon" not in speed_da.dims:
        raise ValueError("ERA5 DataArray must have 'lat' and 'lon' dims.")

    target_lon = lon_grid[0, :]
    target_lat = lat_grid[:, 0]

    speed_interp = speed_da.interp(
        lon=target_lon,
        lat=target_lat,
    )

    arr = speed_interp.values.astype("float32")
    return arr


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def create_figure():
    fig, ax = plt.subplots(figsize=(12, 5))
    return fig, ax


def plot_base_map(ax: plt.Axes, coast_union, muni_clip: gpd.GeoDataFrame) -> None:
    """Plot coastline and municipio boundaries."""
    gpd.GeoSeries(coast_union, crs="EPSG:4326").plot(
        ax=ax, facecolor="none", edgecolor="0.5", linewidth=0.8, zorder=2
    )
    muni_clip.boundary.plot(
        ax=ax, color="0.75", linewidth=0.4, zorder=3
    )


def add_suitability_colorbar(fig: plt.Figure, ax: plt.Axes, mappable) -> None:
    """Vertical colorbar matching height of the map axes."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.03)
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label("Suitability index (0–1)", fontsize=12)


# ---------------------------------------------------------------------------
# Main workflow
# ---------------------------------------------------------------------------

def main() -> None:
    # 1. Load DEM and build grid
    dem, extent, transform = load_dem(DEM)
    lon_grid, lat_grid = build_dem_grid(extent, dem.shape)

    # 2. Load coastline and municipios
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)

    # 3. Load station-based annual metrics
    prcp_annual = load_annual_station_precip(DAILY_PRCP_CSV, year=TARGET_YEAR)
    temp_annual = load_annual_station_temp(DAILY_TEMP_CSV, year=TARGET_YEAR)

    stations = prcp_annual.merge(
        temp_annual[["station", "tmean_annual_c", "tmean_std_c"]],
        on="station",
        how="inner",
    )

    # 4. Interpolate station metrics to DEM grid
    prcp_grid = interpolate_station_to_grid(
        stations, "prcp_annual_mm", lon_grid, lat_grid, method="linear"
    )
    tmean_grid = interpolate_station_to_grid(
        stations, "tmean_annual_c", lon_grid, lat_grid, method="linear"
    )
    tstd_grid = interpolate_station_to_grid(
        stations, "tmean_std_c", lon_grid, lat_grid, method="linear"
    )

    # 5. Load ERA5 wind from 12 ZIPs and interpolate to DEM grid
    speed_mean_da = load_annual_wind_speed_era5_from_zips(
        ERA5_DAILY_ZIP_DIR,
        ERA5_ZIP_TEMPLATE,
        TARGET_YEAR,
    )
    wind_grid = interpolate_era5_to_dem_grid(speed_mean_da, lon_grid, lat_grid)

    # 6. Normalize layers to [0,1]
    elev_norm = normalize(dem)
    prcp_norm = normalize(prcp_grid)
    wind_norm = normalize(wind_grid)
    tstd_norm = normalize(tstd_grid)

    # 7. Mask ocean using coastline polygon (rasterize)
    mask = rasterize(
        [(coast_union, 1)],
        out_shape=dem.shape,
        transform=transform,
        fill=0,
        all_touched=True,
        dtype="uint8",
    )
    ocean_mask = mask == 0

    for arr in (elev_norm, prcp_norm, wind_norm, tstd_norm):
        arr[ocean_mask] = np.nan

    # 8. Suitability index (0–1)
    suitability = (
        W_ELEV * elev_norm
        + W_PRCP * (1.0 - prcp_norm)   # lower precip is better
        + W_WIND * (1.0 - wind_norm)   # lower wind speed is better
        + W_TVAR * (1.0 - tstd_norm)   # lower temp variability is better
    )

    suitability[ocean_mask] = np.nan

    # 9. Plot map
    fig, ax = create_figure()

    im = ax.imshow(
        suitability,
        extent=extent,
        origin="upper",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        zorder=1,
    )

    plot_base_map(ax, coast_union, muni_clip)
    style_axes(ax)
    add_north_arrow(ax)
    add_suitability_colorbar(fig, ax, im)

    ax.set_title(
        "Preliminary Site Suitability Index — Puerto Rico (2020)",
        fontsize=15,
    )

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Saved suitability map to: {OUT_PNG}")

    # ----------------------------------------------------------------------
    # 10. Zonal statistics: mean suitability per municipio -> CSV table
    # ----------------------------------------------------------------------
    muni_stats = []

    for _, row in muni_clip.iterrows():
        geom = row.geometry

        # Rasterize this municipio: 1 inside, 0 outside
        muni_mask = rasterize(
            [(geom, 1)],
            out_shape=dem.shape,
            transform=transform,
            fill=0,
            all_touched=True,
            dtype="uint8",
        )

        vals = suitability[muni_mask == 1]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            mean_val = np.nan
        else:
            mean_val = float(np.nanmean(vals))

        # Municipio name & ID (TIGER/Line typically has NAME & GEOID)
        name = row.get("NAME", row.get("NAMELSAD", "UNKNOWN"))
        geoid = row.get("GEOID", row.get("COUNTYFP", ""))

        muni_stats.append(
            {
                "NAME": name,
                "GEOID": geoid,
                "mean_suitability": mean_val,
            }
        )

    muni_stats_df = pd.DataFrame(muni_stats)
    muni_stats_df = muni_stats_df.sort_values(
        "mean_suitability", ascending=False
    ).reset_index(drop=True)

    muni_stats_df.to_csv(OUT_TABLE, index=False)
    print(f"Saved municipal suitability table to: {OUT_TABLE}")

    print("\nTop 10 municipios by mean suitability:")
    print(muni_stats_df.head(10))


if __name__ == "__main__":
    main()
