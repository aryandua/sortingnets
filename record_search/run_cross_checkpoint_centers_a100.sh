#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/n14_cross_latest_radius2"
mkdir -p "${run_dir}"
cd "${search_dir}"

# The merged equivalence/SAT island has one representative of 109 defect
# masks. Candidate loading adds its mirrors; lexicographic center selection
# picks exactly one member of every genotype/mirror pair.
exec stdbuf -oL -eL ./gpu_search \
  --candidates "${search_dir}/candidates/n14_cross_latest_best3_basins.json" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 109 \
  --seed 154268642
