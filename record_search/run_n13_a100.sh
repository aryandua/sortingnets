#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n13_a100_run"
checkpoint="${run_dir}/checkpoint.txt"
seeds="${search_dir}/seeds/n13_45.json"

cd "${search_dir}"
mkdir -p "${run_dir}"

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_search_n13 \
    --resume "${checkpoint}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 0 \
    --checkpoint-every 25
else
  exec stdbuf -oL -eL ./gpu_search_n13 \
    --seeds "${seeds}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 0 \
    --checkpoint-every 25
fi
