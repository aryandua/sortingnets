#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_merged_frontier_island"
checkpoint="${run_dir}/checkpoint.txt"
source_checkpoint="${search_dir}/candidates/n14_all_merge2_checkpoint.txt"
mkdir -p "${run_dir}"
cd "${search_dir}"

common_args=(
  --output "${run_dir}"
  --population 8192
  --batch 131072
  --generations 0
  --checkpoint-every 25
  --skip-radius1
  --intensify-centers 0
  --objective inversions
)

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_search \
    --resume "${checkpoint}" \
    "${common_args[@]}"
fi
exec stdbuf -oL -eL ./gpu_search \
  --resume "${source_checkpoint}" \
  "${common_args[@]}"
