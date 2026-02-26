#!/usr/bin/env bash
set -euo pipefail

########################################
# USER SETTINGS — EDIT THESE LINES
########################################

TOKEN="fRqxdgwmIYRvoqkFdbgvCJJQpUFrsqVn"   # copy from get_temp_pr_cdo.sh
STATIONS_CSV="data/raw/noaa/stations/stations_GHCND_*.csv"
DATASET="GHCND"
START="2020-01-01"
END="2020-12-31"
OUTDIR="data/raw/noaa"
SLEEP_BETWEEN="0.2"           # seconds between calls (<= 5 req/s per token)

########################################
# INTERNAL SETTINGS
########################################

mkdir -p "${OUTDIR}/precip"
TMPDIR="${OUTDIR}/tmp_prcp"
mkdir -p "${TMPDIR}"

OUT_CSV="${OUTDIR}/precip/precip_GHCND_2020_2020_tall.csv"
STATION_IDS_FILE="${TMPDIR}/station_ids.txt"

echo "# station,date,datatype,value" > "${OUT_CSV}"

########################################
# Helper: extract station IDs from CSV
########################################

# Take the first column from all station CSVs (assuming it is 'station' or 'id')
# awk -F, 'NR>1 {print $1}' ${STATIONS_CSV} | sort -u > "${STATION_IDS_FILE}" # This line contains and error
awk -F, 'NR>1 {gsub(/"/,"",$1); print $1}' ${STATIONS_CSV} | sort -u > "${STATION_IDS_FILE}"

N_STATIONS=$(wc -l < "${STATION_IDS_FILE}")
echo "Found ${N_STATIONS} stations in ${STATIONS_CSV}"

########################################
# Helper: fetch one station/year from CDO
########################################

fetch_one() {
  local STATION_ID="$1"
  local YEAR="$2"

  local URL="https://www.ncdc.noaa.gov/cdo-web/api/v2/data"
  local PARAMS="datasetid=${DATASET}&stationid=${STATION_ID}&startdate=${YEAR}-01-01&enddate=${YEAR}-12-31&datatypeid=PRCP&limit=1000&units=metric"

  local OUT_JSON="${TMPDIR}/$(echo "${STATION_ID}_${YEAR}" | tr ':' '_').json"

  curl -sS "${URL}?${PARAMS}" \
    -H "token: ${TOKEN}" \
    -o "${OUT_JSON}"

  # If file is empty or has no results, skip
  if ! grep -q '"results"' "${OUT_JSON}" 2>/dev/null; then
    return 0
  fi

  # Append to tall CSV: station,date,datatype,value
  # (GHCND PRCP is in *tenths of mm*)
  jq -r '
    .results[] |
    [.station, .date, .datatype, .value] |
    @csv
  ' "${OUT_JSON}" >> "${OUT_CSV}"
}

########################################
# Main loop over stations
########################################

YEARS="2020"
i=0

while read -r ST; do
  [[ -z "${ST}" ]] && continue
  for Y in ${YEARS}; do
    echo "→ ${ST}  ${Y}"
    fetch_one "${ST}" "${Y}"
    sleep "${SLEEP_BETWEEN}"
  done
  i=$((i+1))
done < "${STATION_IDS_FILE}"

echo "✓ Done. Wrote:"
echo "  ${OUT_CSV}"
echo "Tip: GHCND PRCP is in *tenths of mm*; divide by 10 later to get mm."
