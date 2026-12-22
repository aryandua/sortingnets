#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
parents="${search_dir}/generated_seeds/n14_sat_g4m3_equivalent_g1_51.json"
run_dir="${search_dir}/n14_sat_g4m3_equivalent_g1_screen"
mkdir -p "${run_dir}" "$(dirname "${parents}")"
cd "${search_dir}"

if [[ ! -s "${parents}" ]]; then
  python3 expand_equivalent_seeds.py \
    "${search_dir}/seeds/n14_sat_g4m3_completed_51.json" \
    "${parents}" \
    --n 14 \
    --length 51
fi

exec stdbuf -oL -eL ./gpu_search \
  --seeds "${parents}" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 0 \
  --seed 192268642
