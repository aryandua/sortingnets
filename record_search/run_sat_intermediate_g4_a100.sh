#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14sat_g4_island_1"
checkpoint="${run_dir}/checkpoint.txt"
candidate="${search_dir}/candidates/n14_equivalent_g4_basin05_sat_intermediate.json"
mkdir -p "${run_dir}"
cd "${search_dir}"

common_args=(
  --output "${run_dir}"
  --population 8192
  --batch 131072
  --generations 0
  --checkpoint-every 25
  --intensify-centers 8
)

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_search \
    --resume "${checkpoint}" \
    "${common_args[@]}"
fi
if [[ ! -s "${candidate}" ]]; then
  echo "missing G4 SAT intermediate: ${candidate}" >&2
  exit 2
fi
exec stdbuf -oL -eL ./gpu_search \
  --candidates "${candidate}" \
  --seed 158260723 \
  "${common_args[@]}"
