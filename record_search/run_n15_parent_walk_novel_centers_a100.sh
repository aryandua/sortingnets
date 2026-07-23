#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n15_parent_walk_best7_novel_radius2"
mkdir -p "${run_dir}"
cd "${search_dir}"

exec stdbuf -oL -eL ./gpu_search_n15 \
  --candidates \
  "${search_dir}/candidates/n15_parent_walk_best7_novel_basins.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 54 \
  --seed 225268642
