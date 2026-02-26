#!/usr/bin/env python3
"""
make_muni_reference_map.py

Reference map of Puerto Rico municipalities for the poster.

- Uses the same coastline and TIGER county shapefile paths as make_elev_map.py.
- Plots only coastline + 78 municipios (no DEM, no stations).
- Labels each municipio with a short abbreviation (3 letters or custom),
  using small gray text with a white halo for legibility.
"""

import os

import matplotlib
matplotlib.use("Agg")  # render to file only

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
import matplotlib.patheffects as pe
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union

# ---------------------------------------------------------------------------
# Paths & basic configuration (taken from make_elev_map.py)
# ---------------------------------------------------------------------------

METRIC_CRS = "EPSG:32620"

COAST = "data/external/noaa_pr_coastline/GSHHS_shp/h/GSHHS_h_L1.shp"
MUNI = "data/external/puerto_rico_counties/tl_2024_us_county/tl_2024_us_county.shp"

OUT_PNG = "outputs/maps/muni_reference_map_pr.png"
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)

# Same geographic extent as other PR maps
X_LIM = (-68.0, -65.2)   # longitude
Y_LIM = (17.8, 18.6)     # latitude


# ---------------------------------------------------------------------------
# Degree–minute tick formatters (copied from make_elev_map.py)
# ---------------------------------------------------------------------------

def _degmin_formatter(value: float, hemi_positive: str, hemi_negative: str) -> str:
    """Convert decimal degrees into D°MM'H string with a hemisphere letter."""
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
    return _degmin_formatter(x, hemi_positive="E", hemi_negative="W")


def lat_formatter(y, pos):
    return _degmin_formatter(y, hemi_positive="N", hemi_negative="S")


def style_axes(ax: plt.Axes) -> None:
    """Apply consistent cartographic style to the axes."""
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)

    ax.xaxis.set_major_locator(MultipleLocator(1.0))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))

    ax.xaxis.set_major_formatter(FuncFormatter(lon_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_formatter))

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

    ax.set_xlabel("Longitude", fontsize=13)
    ax.set_ylabel("Latitude", fontsize=13)
    ax.set_aspect("equal", adjustable="box")


def add_north_arrow(ax: plt.Axes, x: float = 0.92, y: float = 0.10, length: float = 0.08) -> None:
    """Draw a simple north arrow in axes coordinates."""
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
        y + length + 0.005,
        "N",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12,
        zorder=5,
    )


# ---------------------------------------------------------------------------
# Data loaders (adapted from make_elev_map.py)
# ---------------------------------------------------------------------------

def load_coastline_union(coast_path: str):
    """Load coastline and build a single polygon including PR and nearby islands."""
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
    """Load Puerto Rico municipios and clip them to the coastline union."""
    muni_all = gpd.read_file(muni_path)
    muni_pr = muni_all[muni_all["STATEFP"] == "72"].copy()

    muni_clip = gpd.clip(
        muni_pr.to_crs(METRIC_CRS), coast_union_proj
    ).to_crs("EPSG:4326")

    return muni_clip


# ---------------------------------------------------------------------------
# Abbreviation helper
# ---------------------------------------------------------------------------

def make_abbrev(name: str) -> str:
    """
    Build a short code for a municipality name.

    - Default: first 3 alphabetic letters, uppercased (e.g., 'Adjuntas' -> 'ADJ').
    - Special cases: custom codes for 'San ...', 'Santa ...', etc., to avoid ambiguity.
    """
    # Normalize simple spacing / accents for matching
    base = name.strip()

    # Custom codes for common ambiguous patterns
    custom = {
        "San Juan": "SJ",
        "San German": "SGE",
        "San Germán": "SGE",
        "San Lorenzo": "SLO",
        "San Sebastian": "SSE",
        "San Sebastián": "SSE",
        "San German Municipio": "SGE",
        "San Sebastian Municipio": "SSE",
        "Santa Isabel": "SIS",
        "Toa Alta": "TAL",
        "Toa Baja": "TBA",
        "Trujillo Alto": "TRA",
    }
    if base in custom:
        return custom[base]

    # Generic: take first 3 alphabetic chars ignoring spaces
    letters = [ch for ch in base if ch.isalpha()]
    if not letters:
        return base[:3].upper()
    return "".join(letters[:3]).upper()


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def create_figure() -> tuple[plt.Figure, plt.Axes]:
    """Create a figure for the reference map."""
    fig, ax = plt.subplots(figsize=(8, 6))
    return fig, ax


def plot_base_map(ax: plt.Axes, coast_union, muni_clip: gpd.GeoDataFrame) -> None:
    """Plot coastline and municipal boundaries."""
    # Coastline outline
    gpd.GeoSeries(coast_union, crs="EPSG:4326").plot(
        ax=ax,
        facecolor="none",
        edgecolor="0.4",
        linewidth=1.0,
        zorder=1,
    )

    # Municipal boundaries
    muni_clip.boundary.plot(
        ax=ax,
        color="0.6",
        linewidth=0.6,
        zorder=2,
    )


def add_municipality_labels(ax: plt.Axes, muni_clip: gpd.GeoDataFrame) -> None:
    """
    Label each municipio with its full name using representative points
    (guaranteed to lie inside the polygon).

    Style: small gray text, normal font (like the green map),
    with a white halo for legibility.
    """
    for _, row in muni_clip.iterrows():
        geom = row.geometry
        if geom.is_empty:
            continue

        rep = geom.representative_point()
        x, y = rep.x, rep.y
        name = row.get("NAME", "")

        text = ax.text(
            x,
            y,
            name,              # full name, like the green map
            ha="center",
            va="center",
            fontsize=2.5,      # small but still readable on a poster
            color="0.3",       # same gray you already have
            fontweight="normal",
            fontstyle="normal",
            zorder=3,
        )
        # keep the white halo so letters stay readable over lines
        text.set_path_effects([
            pe.Stroke(linewidth=1.0, foreground="white"),
            pe.Normal(),
        ])

    # OPTIONAL: label Isla de Mona (comment out if not desired)
    # text = ax.text(
    #     -67.94,
    #     18.09,
    #     "Isla de Mona",
    #     ha="center",
    #     va="center",
    #     fontsize=5.0,
    #     color="0.3",
    #     fontweight="normal",
    #     fontstyle="normal",
    #     zorder=3,
    # )
    # text.set_path_effects([
    #     pe.Stroke(linewidth=1.0, foreground="white"),
    #     pe.Normal(),
    # ])

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate the municipality reference map for Puerto Rico."""
    coast_union, coast_union_proj = load_coastline_union(COAST)
    muni_clip = load_municipalities(MUNI, coast_union_proj)

    fig, ax = create_figure()
    plot_base_map(ax, coast_union, muni_clip)
    add_municipality_labels(ax, muni_clip)

    style_axes(ax)
    add_north_arrow(ax)

    ax.set_title("Municipalities of Puerto Rico (Reference Map)", fontsize=14)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Saved municipality reference map to: {OUT_PNG}")


if __name__ == "__main__":
    main()
