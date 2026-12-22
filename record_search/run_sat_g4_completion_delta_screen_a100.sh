#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_sat_g4_completion_delta_g1_screen"
mkdir -p "${run_dir}"
cd "${search_dir}"

exec stdbuf -oL -eL ./gpu_search \
  --seeds "${search_dir}/generated_seeds/n14_sat_g4_equivalent_completion_delta_g1_51.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 0 \
  --seed 169268642
