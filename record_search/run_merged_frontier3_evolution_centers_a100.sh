#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_merged_frontier3_evolution_radius2"
mkdir -p "${run_dir}"
cd "${search_dir}"

exec stdbuf -oL -eL ./gpu_search \
  --candidates "${search_dir}/candidates/n14_merged_frontier3_evolution_new_genotypes.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --genotype-centers \
  --intensify-centers 68 \
  --seed 196268642
