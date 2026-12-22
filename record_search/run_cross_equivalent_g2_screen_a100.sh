#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_cross_equivalent_g2_screen"
mkdir -p "${run_dir}"
cd "${search_dir}"

# First screen the much larger second expansion without committing GPU time
# to every radius-two basin. The archived baseline determines which genuinely
# new masks and genotypes deserve exact follow-up.
exec stdbuf -oL -eL ./gpu_search \
  --seeds "${search_dir}/generated_seeds/n14_cross_completed_equivalent_g2_51.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 0 \
  --seed 161268642
