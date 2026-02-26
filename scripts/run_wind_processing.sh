#!/usr/bin/env bash
# ----------------------------------------------------------
# Simple wrapper to run pr_ngvla_wind_cli.py for NOAA CDO data
# Processes daily wind data (AWND) into a clean CSV
# Usage: ./scripts/run_wind_processing.sh
# ----------------------------------------------------------

# Define input and output paths
STATIONS="data/raw/noaa/stations/stations_GHCND_BBOX_17.50_-68.00_18.55_-65.00_2020-01-01_2020-12-31.csv"
WIND="data/raw/noaa/wind/wind_GHCND_2020_2020_tall.csv"
OUT_DAILY="data/processed/daily_pr_2020_wind.csv"

# Run the CLI
echo "Running PR-nGVLA wind processing (AWND)..."
python src/pr_ngvla_wind_cli.py \
  --stations "$STATIONS" \
  --wind "$WIND" \
  --out-daily "$OUT_DAILY"

# Confirm success
if [ $? -eq 0 ]; then
  echo "Wind processing complete. Output saved to $OUT_DAILY"
else
  echo "Error: wind processing failed. Check your file paths and logs."
  exit 1
fi
