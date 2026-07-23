#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n15_q_suffix_dqn_explore_parent4_late_block5"
mkdir -p "${run_dir}"
cd "${search_dir}"

exec stdbuf -oL -eL ./gpu_search_n15 \
  --seeds "${search_dir}/seeds/n15_q_suffix_dqn_explore_episode1000_parent4_56.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --contract-block 5 \
  --contract-start 51 \
  --contract-stop 52 \
  --seed 260268642
