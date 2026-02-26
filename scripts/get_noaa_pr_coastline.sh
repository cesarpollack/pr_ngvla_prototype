#!/usr/bin/env bash
set -euo pipefail

# ------------------------------------------------------------
# Download NOAA/NCEI GSHHG shapefiles and clip to Puerto Rico
# Output: data/external/noaa_pr_coastline/pr_coastline.shp
# Requires: unzip; (optional) GDAL/ogr2ogr for clipping
# ------------------------------------------------------------

DEST="data/external/noaa_pr_coastline"
URL="https://www.ngdc.noaa.gov/mgg/shorelines/data/gshhg/latest/gshhg-shp-2.3.7.zip"
ZIP="$DEST/gshhg-shp-2.3.7.zip"

# Puerto Rico bbox (lon_min, lat_min, lon_max, lat_max)
# Adjust if you want a wider frame around the island.
BBOX_MIN_LON="-68.0"
BBOX_MIN_LAT="17.5"
BBOX_MAX_LON="-65.0"
BBOX_MAX_LAT="18.6"

mkdir -p "$DEST"

echo "Downloading GSHHG shapefiles from NOAA/NCEI..."
curl -L "$URL" -o "$ZIP"

echo "Unzipping..."
unzip -o "$ZIP" -d "$DEST"

# Choose the resolution layer: i = intermediate (~1:1,000,000), good balance
SRC_SHP="$DEST/GSHHS_shp/i/GSHHS_i_L1.shp"

# If GDAL is available, clip to PR bbox to keep files small
if command -v ogr2ogr >/dev/null 2>&1; then
  echo "Clipping to Puerto Rico bbox..."
  ogr2ogr -skipfailures \
    -spat "$BBOX_MIN_LON" "$BBOX_MIN_LAT" "$BBOX_MAX_LON" "$BBOX_MAX_LAT" \
    "$DEST/pr_coastline.shp" "$SRC_SHP"
  echo "Done. Shapefile saved to: $DEST/pr_coastline.shp"
else
  echo "GDAL/ogr2ogr not found. Using full world coastline:"
  echo "Use this path in your map script: $SRC_SHP"
  echo "(Optional) Install GDAL to clip: conda install -c conda-forge gdal"
fi
