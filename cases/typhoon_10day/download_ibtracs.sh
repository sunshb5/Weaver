#!/usr/bin/env bash
# Download the official, version-pinned IBTrACS list used by this case.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${CASE_DIR}/data/ibtracs"
OUTPUT_FILE="${OUTPUT_DIR}/ibtracs.WP.list.v04r01.csv"
PART_FILE="${OUTPUT_FILE}.part"
# The WP subset contains Yutu and avoids fetching the 332 MB all-storm table.
# The v04r01 CSV directory is part of NOAA's current official access layout.
URL="https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.WP.list.v04r01.csv"

mkdir -p "${OUTPUT_DIR}"
trap 'rm -f "${PART_FILE}"' EXIT
# Resume an interrupted temporary transfer when the caller has a short wall
# time limit; the final target is still replaced only after a complete fetch.
curl --fail --location --retry 3 --continue-at - --output "${PART_FILE}" "${URL}"
mv -f "${PART_FILE}" "${OUTPUT_FILE}"
trap - EXIT
printf 'Downloaded %s\n' "${OUTPUT_FILE}"
