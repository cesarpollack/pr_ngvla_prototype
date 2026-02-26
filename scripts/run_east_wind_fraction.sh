#!/usr/bin/env bash

# ----------------------------------------------------------
# run_east_wind_fraction.sh
#
# Compute monthly fraction of easterly winds (45°–135°)
# for the 5 Puerto Rico climate regions.
#
# Inputs:
#   data/processed/era5_daily_wind_regions_2020.csv
#
# Outputs:
#   results/east_fraction_by_region_2020.csv
#   figures/wind_east_fraction_2020.png
#
# Usage:
#   ./run_east_wind_fraction.sh
# ----------------------------------------------------------

# Exit on error
set -e

# Activate Conda environment (optional — edit if needed)
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate meteo_research_ngVLA

echo "[INFO] Running east-wind fraction analysis..."

INPUT="data/processed/era5_daily_wind_regions_2020.csv"
OUTCSV="results/east_fraction_by_region_2020.csv"
OUTFIG="figures/wind_east_fraction_2020.png"

# Ensure directories exist
mkdir -p results
mkdir -p figures

python src/make_wind_east_fraction_timeseries.py \
  --in-csv "$INPUT" \
  --out-csv "$OUTCSV" \
  --out-fig "$OUTFIG"

echo "[INFO] Done!"
echo "[INFO] Output table   -> $OUTCSV"
echo "[INFO] Output figure  -> $OUTFIG"
