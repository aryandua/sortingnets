#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

binary="${1:?binary is required}"
corpus="${2:?candidate corpus filename is required}"
run_tag="${3:?run tag is required}"
center_count="${4:?center count is required}"
random_seed="${5:?random seed is required}"
intensify_max_failures="${6:-}"
if ! [[ "${center_count}" =~ ^[1-9][0-9]*$ ]]; then
  echo "center count must be a positive integer" >&2
  exit 2
fi
if ! [[ "${random_seed}" =~ ^[1-9][0-9]*$ ]]; then
  echo "random seed must be a positive integer" >&2
  exit 2
fi
if [[ -n "${intensify_max_failures}" ]] &&
   ! [[ "${intensify_max_failures}" =~ ^[1-9][0-9]*$ ]]; then
  echo "intensify max failures must be a positive integer" >&2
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

extra_args=()
if [[ -n "${intensify_max_failures}" ]]; then
  extra_args+=(
    --intensify-max-failures "${intensify_max_failures}"
  )
fi

exec stdbuf -oL -eL "./${binary}" \
  --candidates "${search_dir}/candidates/${corpus}" \
  --output "${run_dir}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --skip-radius1 \
  --intensify-centers "${center_count}" \
  --genotype-centers \
  --seed "${random_seed}" \
  "${extra_args[@]}"
