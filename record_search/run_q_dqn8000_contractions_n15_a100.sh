#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
seed_file="${search_dir}/seeds/n15_q_suffix_dqn_episode8000_novel_56.json"
run_root="${search_dir}/n15_q_suffix_dqn8000_contractions"
mkdir -p "${run_root}"
cd "${search_dir}"

for block in 2 3; do
  run_dir="${run_root}/block${block}"
  if [[ -s "${run_dir}/status.json" ]] &&
     grep -q '"phase": "contraction-complete"' \
       "${run_dir}/status.json"; then
    echo "Q-DQN8000 contraction block=${block} already complete"
    continue
  fi
  echo "Q-DQN8000 contraction starting block=${block}"
  stdbuf -oL -eL ./gpu_search_n15 \
    --seeds "${seed_file}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --contract-block "${block}" \
    --seed "$((283268642 + block))"
  echo "Q-DQN8000 contraction completed block=${block}"
done
echo "Q-DQN8000 contraction queue exhausted without a record"
