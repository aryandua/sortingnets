#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n13_sat_radius3"
candidate="${search_dir}/n13_sat_best_candidate.json"
completed="${run_dir}/radius3.completed"
mkdir -p "${run_dir}"
cd "${search_dir}"

if [[ -e "${completed}" ]]; then
  echo "n13 SAT-hybrid radius3 already complete"
  exit 0
fi
set +e
stdbuf -oL -eL ./gpu_search_n13 \
  --candidates "${candidate}" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --intensify-centers 1 \
  --radius3-centers 1 \
  --radius3-positions 2,6,9,11,14,20,22,23,27,29 \
  --seed 152260723
result=$?
set -e
if [[ "${result}" -eq 0 ]]; then
  touch "${completed}"
fi
exit "${result}"
