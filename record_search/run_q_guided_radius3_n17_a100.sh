#!/bin/bash
set -euo pipefail

source_corpus="${1:?source candidate corpus filename is required}"
template_corpus="${2:?output template corpus filename is required}"
run_tag="${3:?run tag is required}"
checkpoint="${4:?Q checkpoint path relative to repository is required}"
seed_base="${5:?seed base is required}"
source_count="${6:-}"
shards="${7:-4}"
if [[ "${source_corpus}" == */* || "${template_corpus}" == */* ||
      "${run_tag}" == */* || "${checkpoint}" == /* ]]; then
  echo "corpus/tag arguments must be filenames and checkpoint must be relative" >&2
  exit 2
fi
if [[ ! "${shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "shard count must be positive" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
source_path="${search_dir}/candidates/${source_corpus}"
template_path="${search_dir}/candidates/${template_corpus}"
pool_dir="${search_dir}/${run_tag}_pools"

cd "${repo_dir}"
if [[ ! -s "${template_path}" ]]; then
  source_args=()
  if [[ -n "${source_count}" ]]; then
    source_args=(--source-count "${source_count}")
  fi
  "${python_bin}" record_search/build_q_guided_radius3.py \
    "${repo_dir}/${checkpoint}" \
    "${source_path}" \
    "${template_path}" \
    "${pool_dir}" \
    --n 17 \
    --length 70 \
    --positions 12 \
    --exact-positions 6 \
    --actions 16 \
    --exact-actions 8 \
    --minimum-position 32 \
    "${source_args[@]}" \
    --device cuda
fi

make -C record_search gpu_search_n17
exec bash record_search/run_q_guided_radius3_shards.sh \
  gpu_search_n17 \
  "${template_corpus}" \
  "${run_tag}" \
  "${seed_base}" \
  "${shards}"
