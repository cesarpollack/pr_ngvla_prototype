#!/usr/bin/env bash
# ------------------------------------------------------------
# Download the official Puerto Rico 78 municipalities shapefile
# Source: U.S. Census Bureau TIGER/Line 2023 COUNTY shapefiles
# Output: data/external/puerto_rico_counties/tl_2023_72_county.shp
# ------------------------------------------------------------

set -euo pipefail

DEST="data/external/puerto_rico_counties"
ZIP="$DEST/tl_2023_72_county.zip"
URL="https://www2.census.gov/geo/tiger/TIGER2023/COUNTY/tl_2023_72_county.zip"

echo "Downloading Puerto Rico municipalities shapefile (78 counties)..."
mkdir -p "$DEST"
curl -L "$URL" -o "$ZIP"

echo "Unzipping shapefile..."
unzip -o "$ZIP" -d "$DEST"

echo "Done!"
echo "Shapefile ready at: $DEST/tl_2023_72_county.shp"
echo "Use in Python as:"
echo "  muni_78 = gpd.read_file('$DEST/tl_2023_72_county.shp')"
