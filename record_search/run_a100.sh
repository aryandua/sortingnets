#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

project=/workspace/sortingnets-record-search
search_dir="${project}/record_search"
run_dir="${search_dir}/a100_run"
checkpoint="${run_dir}/checkpoint.txt"
seeds="${project}/eval_results/n14_ep70000_fixed2/unique_networks_len51.json"

cd "${search_dir}"
mkdir -p "${run_dir}"

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_search \
    --resume "${checkpoint}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 0 \
    --checkpoint-every 25
else
  exec stdbuf -oL -eL ./gpu_search \
    --seeds "${seeds}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 0 \
    --checkpoint-every 25
fi
