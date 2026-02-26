#!/usr/bin/env bash
set -euo pipefail

########################################
# USER SETTINGS — edit these lines
########################################
TOKEN="fRqxdgwmIYRvoqkFdbgvCJJQpUFrsqVn"          # your CDO token
STATIONS_CSV="data/raw/noaa/stations/stations_GHCND_*.csv"  # path/pattern to your station list CSV
DATASET="GHCND"                                   # do not change for daily stations
START="2020-01-01"                                # demo window start (YYYY-MM-DD)
END="2020-12-31"                                  # demo window end   (YYYY-MM-DD)
OUTDIR="data/raw/noaa"                            # output folder
SLEEP_BETWEEN="0.2"                               # seconds between calls (<=5 req/s per token)

########################################
# DO NOT EDIT BELOW
########################################
BASE="https://www.ncei.noaa.gov/cdo-web/api/v2"
mkdir -p "${OUTDIR}/json_wind" "${OUTDIR}/logs_wind" "${OUTDIR}/wind"

# Token fallback from file if you prefer
if [[ "$TOKEN" == "PUT_YOUR_TOKEN_HERE" && -f ncei.token ]]; then
  TOKEN="$(< ncei.token)"
fi
if [[ -z "$TOKEN" || "$TOKEN" == "PUT_YOUR_TOKEN_HERE" ]]; then
  echo "ERROR: Put your NOAA CDO token in TOKEN=... or in 'ncei.token'." >&2
  exit 1
fi

# Tools
command -v curl >/dev/null || { echo "ERROR: curl not found"; exit 1; }
command -v jq   >/dev/null || { echo "ERROR: jq not found (install it)"; exit 1; }

# Resolve the stations CSV (supports wildcard)
CSV_FILE=$(ls -1 ${STATIONS_CSV} 2>/dev/null | head -1 || true)
if [[ -z "${CSV_FILE}" ]]; then
  echo "ERROR: Could not find stations CSV at '${STATIONS_CSV}'" >&2
  exit 1
fi
echo "Using stations file: ${CSV_FILE}"

# Extract station IDs (first column), strip quotes, skip header
STATION_IDS_FILE="${OUTDIR}/wind/station_ids_wind.txt"
tail -n +2 "${CSV_FILE}" | cut -d, -f1 | tr -d '"' > "${STATION_IDS_FILE}"
N_STATIONS=$(wc -l < "${STATION_IDS_FILE}" | tr -d ' ')
echo "Stations to query for wind: ${N_STATIONS}"

# Compute year list from START..END (inclusive)
Y1=$(date -d "${START}" +%Y)
Y2=$(date -d "${END}" +%Y)
YEARS=$(seq "${Y1}" "${Y2}")

# Output CSV (tall/long format)
OUT_CSV="${OUTDIR}/wind/wind_${DATASET}_${Y1}_${Y2}_tall.csv"
echo "station,date,datatype,value" > "${OUT_CSV}"

# Function to fetch one station, one year
fetch_one() {
  local ST="$1"
  local Y="$2"
  local URL="${BASE}/data?datasetid=${DATASET}&stationid=${ST}&datatypeid=AWND&startdate=${Y}-01-01&enddate=${Y}-12-31&limit=1000"
  local JOUT="${OUTDIR}/json_wind/${ST//:/_}_${Y}_wind.json"

  # call API
  curl -f -sS -H "token: ${TOKEN}" "${URL}" -o "${JOUT}" \
    || { echo "WARN: HTTP error for ${ST} ${Y} (wind) — skipping" | tee -a "${OUTDIR}/logs_wind/errors_wind.log"; return 0; }

  # If there are no results, skip
  if ! jq -e '.results' "${JOUT}" >/dev/null 2>&1; then
    echo "INFO: No wind results for ${ST} ${Y}" >> "${OUTDIR}/logs_wind/empty_wind.log"
    return 0
  fi

  # Append rows: station,date,datatype,value  (date trimmed to YYYY-MM-DD)
  jq -r '.results[]? | [ .station, (.date|sub("T.*$";"")), .datatype, .value ] | @csv' "${JOUT}" \
    >> "${OUT_CSV}"
}

# Loop stations × years
i=0
while read -r ST; do
  [[ -z "${ST}" ]] && continue
  for Y in ${YEARS}; do
    echo "→ (wind) ${ST}  ${Y}"
    fetch_one "${ST}" "${Y}"
    # be kind to the API (5 req/s limit)
    sleep "${SLEEP_BETWEEN}"
  done
  i=$((i+1))
done < "${STATION_IDS_FILE}"

echo "✓ Done (wind). Wrote:"
echo "  ${OUT_CSV}"
echo "Datatype: AWND (average daily wind speed, m/s)"
