#!/usr/bin/env bash
# ----------------------------------------------------------
# Simple wrapper to run pr_ngvla_prcp_cli.py for NOAA CDO data
# Processes daily precipitation data into a clean CSV
# Usage: ./scripts/run_prcp_processing.sh
# ----------------------------------------------------------

# Define input and output paths
STATIONS="data/raw/noaa/stations/stations_GHCND_BBOX_17.50_-68.00_18.55_-65.00_2020-01-01_2020-12-31.csv"
PRCP_TALL="data/raw/noaa/precip/precip_GHCND_2020_2020_tall.csv"
OUT_DAILY="data/processed/daily_prcp_pr.csv"

# Run the CLI
echo "Running PR-ngVLA precipitation processing..."
python src/pr_ngvla_prcp_cli.py \
  --stations "$STATIONS" \
  --tall-prcp "$PRCP_TALL" \
  --out-daily "$OUT_DAILY"

# Confirm success
if [ $? -eq 0 ]; then
  echo "Processing complete. Output saved to $OUT_DAILY"
else
  echo "Error: precipitation processing failed. Check your file paths and logs."
  exit 1
fi
