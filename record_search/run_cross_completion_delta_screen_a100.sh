#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
first_run_dir="${search_dir}/n14_cross_completion_delta_g1_screen"
second_run_dir="${search_dir}/n14_all_lineages_completion_delta_g1_screen"
cd "${search_dir}"

if [[ ! -s "${first_run_dir}/status.json" ]] ||
   ! grep -q '"phase": "stopped"' "${first_run_dir}/status.json"; then
  mkdir -p "${first_run_dir}"
  exec stdbuf -oL -eL ./gpu_search \
    --seeds "${search_dir}/generated_seeds/n14_cross_equivalent_completion_delta_g1_51.json" \
    --output "${first_run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 1 \
    --skip-radius1 \
    --intensify-centers 0 \
    --seed 166268642
fi

mkdir -p "${second_run_dir}"
exec stdbuf -oL -eL ./gpu_search \
  --seeds "${search_dir}/generated_seeds/n14_all_lineages_completion_delta_g1_51.json" \
  --output "${second_run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 0 \
  --seed 172268642
