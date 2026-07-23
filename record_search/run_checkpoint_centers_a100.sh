#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_sat_reheat8_radius2"
mkdir -p "${run_dir}"
cd "${search_dir}"

# Reheating preserves the three-input optimum while producing genotypes whose
# exact repair neighborhoods have not been scanned.  The corpus has one
# representative of each of 39 failure masks, so all 39 centers are distinct.
exec stdbuf -oL -eL ./gpu_search \
  --candidates "${search_dir}/candidates/n14_sat_hybrid_reheat8_best3_basins.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 39 \
  --seed 153268642
