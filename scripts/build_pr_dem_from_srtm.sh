#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="data/external/dem"
RAW_DIR="${OUT_DIR}/srtm_tiles"
OUT_TIF="${OUT_DIR}/pr_dem_30m.tif"
MERGED="${OUT_DIR}/pr_srtm_merged.tif"

mkdir -p "${OUT_DIR}" "${RAW_DIR}"

if [[ -f "${OUT_TIF}" ]]; then
  echo "✓ DEM already exists at: ${OUT_TIF}"
  echo "  Delete it first if you want to re-generate."
  exit 0
fi

# Check that we have at least one tile
FILES=$(find "${RAW_DIR}" -maxdepth 1 -type f \( -iname "*.hgt" -o -iname "*.tif" \))
if [[ -z "${FILES}" ]]; then
  echo "ERROR: No SRTM tiles found in ${RAW_DIR}."
  echo "Place your N18W068 / N18W067 HGT or GeoTIFF files there and re-run."
  exit 1
fi

# Check GDAL
for cmd in gdal_merge.py gdalwarp; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: ${cmd} not found. Install GDAL (e.g. 'conda install -c conda-forge gdal')." >&2
    exit 1
  fi
done

echo "Merging SRTM tiles into ${MERGED}..."
gdal_merge.py -o "${MERGED}" -of GTiff ${FILES}

echo "Warping, clipping, and resampling to ~30 m..."
XRES="0.0002777778"
YRES="0.0002777778"

gdalwarp \
  -t_srs EPSG:4326 \
  -te -68.5 17.4 -64.5 19.0 \
  -tr "${XRES}" "${YRES}" \
  -r bilinear \
  -of GTiff \
  -co "COMPRESS=LZW" \
  -co "TILED=YES" \
  -co "BIGTIFF=YES" \
  "${MERGED}" \
  "${OUT_TIF}"

echo "✓ Done. Wrote DEM:"
echo "  ${OUT_TIF}"
