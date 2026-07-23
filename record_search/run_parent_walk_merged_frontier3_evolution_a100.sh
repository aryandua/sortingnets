#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_parent_walk_merged_frontier3_evolution"
checkpoint="${run_dir}/checkpoint.txt"
mkdir -p "${run_dir}"
cd "${search_dir}"

common_args=(
  --parent-walk
  --output "${run_dir}"
  --population 8192
  --batch 131072
  --generations 0
  --checkpoint-every 25
  --parent-contract-samples 64
  --parent-guided-samples 16
  --parent-broad-every 50
  --seed 197268642
)

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_parent_walk_n14 \
    --resume "${checkpoint}" \
    "${common_args[@]}"
fi
exec stdbuf -oL -eL ./gpu_parent_walk_n14 \
  --candidates "${search_dir}/seeds/n14_merged_frontier3_evolution_completed_51.json" \
  "${common_args[@]}"
