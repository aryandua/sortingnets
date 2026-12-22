#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

binary="${1:?binary is required}"
corpus="${2:?candidate corpus filename is required}"
candidate_index="${3:?candidate index is required}"
run_tag="${4:?run tag is required}"
positions="${5:?comma-separated positions are required}"
random_seed="${6:?random seed is required}"
if ! [[ "${candidate_index}" =~ ^[0-9]+$ ]]; then
  echo "candidate index must be a nonnegative integer" >&2
  exit 2
fi
if ! [[ "${positions}" =~ ^[0-9]+(,[0-9]+){2,}$ ]]; then
  echo "positions must contain at least three comma-separated integers" >&2
  exit 2
fi
if ! [[ "${random_seed}" =~ ^[1-9][0-9]*$ ]]; then
  echo "random seed must be a positive integer" >&2
  exit 2
fi
if [[ "${binary}" == */* || "${corpus}" == */* || "${run_tag}" == */* ]]; then
  echo "binary, corpus, and run tag must be plain filenames" >&2
  exit 2
fi

search_dir=/workspace/sortingnets-record-search/record_search
run_dir="${search_dir}/${run_tag}"
mkdir -p "${run_dir}"
cd "${search_dir}"

exec stdbuf -oL -eL "./${binary}" \
  --candidates "${search_dir}/candidates/${corpus}" \
  --candidate-index "${candidate_index}" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers 0 \
  --radius3-centers 1 \
  --radius3-positions "${positions}" \
  --genotype-centers \
  --seed "${random_seed}"
