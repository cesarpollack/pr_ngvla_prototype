#!/usr/bin/env bash
set -euo pipefail

########################################
# USER SETTINGS — edit these lines
########################################
DATASET="GHCND"              # GHCN-Daily stations
START="2020-01-01"           # YYYY-MM-DD
END="2020-12-31"             # YYYY-MM-DD
OUTDIR="data/raw/noaa/stations"             # output folder
TOKEN="fRqxdgwmIYRvoqkFdbgvCJJQpUFrsqVn"  # paste your NOAA CDO token here

# Bounding box for Puerto Rico (CDO parameter extent is S,W,N,E. The order depends on which NOAA API)
BBOX_S="17.50"               # south  latitude
BBOX_W="-68.00"              # west   longitude
BBOX_N="18.55"               # north  latitude
BBOX_E="-65.00"              # east   longitude

########################################
# DO NOT EDIT BELOW
########################################
mkdir -p "$OUTDIR"

# Token fallback if you prefer to keep token in a file
if [[ "$TOKEN" == "PUT_YOUR_TOKEN_HERE" && -f ncei.token ]]; then
  TOKEN="$(< ncei.token)"
fi
if [[ -z "$TOKEN" || "$TOKEN" == "PUT_YOUR_TOKEN_HERE" ]]; then
  echo "ERROR: Set TOKEN in the script or create a 'ncei.token' file with your key." >&2
  exit 1
fi

BASE="https://www.ncei.noaa.gov/cdo-web/api/v2"
EXTENT="${BBOX_S},${BBOX_W},${BBOX_N},${BBOX_E}"  # S,W,N,E
URL="${BASE}/stations?datasetid=${DATASET}&extent=${EXTENT}&startdate=${START}&enddate=${END}&limit=1000"

STAMP="${DATASET}_BBOX_${BBOX_S}_${BBOX_W}_${BBOX_N}_${BBOX_E}_${START}_${END}"
JSON="${OUTDIR}/stations_${STAMP}.json"
CSV="${OUTDIR}/stations_${STAMP}.csv"

echo "Fetching stations:"
echo "  $URL"
curl -f -sS -H "token: ${TOKEN}" "$URL" -o "$JSON" \
  || { echo "ERROR: HTTP failure from CDO API (check token/dates/network)."; exit 1; }

# Need jq for CSV
if ! command -v jq >/dev/null 2>&1; then
  echo "WARNING: 'jq' not found. Keeping JSON only at: $JSON"
  exit 0
fi

# Ensure payload has .results, then write CSV
if ! jq -e '.results' "$JSON" >/dev/null 2>&1; then
  echo "ERROR: API response missing .results. Full payload below:" >&2
  cat "$JSON" >&2
  exit 1
fi

jq -r '
(["id","name","latitude","longitude","elevation","mindate","maxdate"]|@csv),
  (.results[] | [
     .id, .name,
     (.latitude // null), (.longitude // null), (.elevation // null),
     .mindate, .maxdate
  ] | @csv)
' "$JSON" > "$CSV"

echo -n "✓ Stations returned: "
jq '.results | length' "$JSON"
echo "✓ Wrote:"
echo "  $JSON"
echo "  $CSV"
