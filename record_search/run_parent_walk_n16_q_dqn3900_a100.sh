#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n16_parent_walk_q_dqn3900"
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
  --parent-contract-samples 128
  --parent-guided-samples 32
  --parent-broad-every 75
  --parent-archive-failures 48
  --seed 266268642
)

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_parent_walk_n16 \
    --resume "${checkpoint}" \
    "${common_args[@]}"
fi
exec stdbuf -oL -eL ./gpu_parent_walk_n16 \
  --candidates \
  "${search_dir}/seeds/n16_q_suffix_dqn_episode3900_novel_60.json" \
  "${common_args[@]}"
