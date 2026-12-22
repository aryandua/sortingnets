#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n15_q_ensemble_novel_radius2"
mkdir -p "${run_dir}"
cd "${search_dir}"

exec stdbuf -oL -eL ./gpu_search_n15 \
  --candidates "${search_dir}/candidates/n15_q_ensemble_novel_best7.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 21 \
  --genotype-centers \
  --seed 229268642
