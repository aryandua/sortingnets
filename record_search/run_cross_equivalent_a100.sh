#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_cross_equivalent_g1"
mkdir -p "${run_dir}"
cd "${search_dir}"

# The valid parents recovered from evolved defects expose different deletion
# neighborhoods after exact identity rewrites. Screen every deletion, then
# exhaust radius two around one representative of each of the best 64 masks.
exec stdbuf -oL -eL ./gpu_search \
  --seeds "${search_dir}/generated_seeds/n14_cross_completed_equivalent_g1_51.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 0 \
  --checkpoint-every 25 \
  --skip-radius1 \
  --intensify-centers 64 \
  --seed 156268642
