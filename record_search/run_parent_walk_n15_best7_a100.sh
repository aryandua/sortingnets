#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n15_parent_walk_best7"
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
  --parent-archive-failures 8
  --seed 221268642
)

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_parent_walk_n15 \
    --resume "${checkpoint}" \
    "${common_args[@]}"
fi
exec stdbuf -oL -eL ./gpu_parent_walk_n15 \
  --candidates "${search_dir}/seeds/n15_multilevel_best7_completed_56.json" \
  "${common_args[@]}"
