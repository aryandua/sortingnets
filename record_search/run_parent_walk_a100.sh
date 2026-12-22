#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_parent_walk_mask_guided"
checkpoint="${run_dir}/checkpoint.txt"
parents="${search_dir}/generated_seeds/n14_all_lineages_valid_insertions_51.json"
mkdir -p "${run_dir}" "$(dirname "${parents}")"
cd "${search_dir}"

# Reconstruct the valid parent manifold directly from the tracked score-three
# frontier if the generated corpus was not preserved with the workspace.
if [[ ! -s "${parents}" ]]; then
  python3 complete_candidate_insertions.py \
    "${search_dir}/candidates/n14_all_lineages_best3.json" \
    "${parents}" \
    --n 14 \
    --length 50 \
    --workers "$(nproc)"
fi

common_args=(
  --parent-walk
  --output "${run_dir}"
  --population 8192
  --batch 131072
  --generations 0
  --checkpoint-every 25
  --parent-contract-samples 64
  --parent-guided-samples 16
  --parent-broad-every 100
  --seed 176268642
)

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL ./gpu_parent_walk_n14 \
    --resume "${checkpoint}" \
    "${common_args[@]}"
fi
exec stdbuf -oL -eL ./gpu_parent_walk_n14 \
  --candidates "${parents}" \
  "${common_args[@]}"
