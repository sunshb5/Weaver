#!/usr/bin/env bash
# Download the public-domain Natural Earth 1:110m country boundaries used only
# for the geographic context layer in the track figure.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${CASE_DIR}/data/maps"
OUTPUT_FILE="${OUTPUT_DIR}/ne_110m_admin_0_countries.geojson"
PART_FILE="${OUTPUT_FILE}.part"
URL="https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"

mkdir -p "${OUTPUT_DIR}"
trap 'rm -f "${PART_FILE}"' EXIT
curl --fail --location --retry 3 --continue-at - --output "${PART_FILE}" "${URL}"
mv -f "${PART_FILE}" "${OUTPUT_FILE}"
trap - EXIT
printf 'Downloaded %s\n' "${OUTPUT_FILE}"
