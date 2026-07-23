#!/bin/bash
set -uo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
queue_dir="${search_dir}/n14_unified_delta_radius2"
mkdir -p "${queue_dir}"
cd "${search_dir}"

# These corpora contain new comparator sequences for already known failure
# masks.  Mirror-canonical genotype centers are required here: mask
# deduplication would silently skip distinct radius-two neighborhoods.
jobs=(
  "all_lineages_completion_delta|n14_all_lineages_completion_delta_new_genotypes.json|21|174268642"
  "all_merge2|n14_all_merge2_new_genotypes.json|54|175268642"
)

child_pid=
stop_child() {
  if [[ -n "${child_pid}" ]]; then
    kill -TERM "${child_pid}" 2>/dev/null || true
    wait "${child_pid}" 2>/dev/null || true
  fi
  exit 0
}
trap stop_child TERM INT

for entry in "${jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_file="${remainder%%|*}"
  remainder="${remainder#*|}"
  center_count="${remainder%%|*}"
  seed="${remainder#*|}"
  run_dir="${queue_dir}/${label}"
  completed="${run_dir}/radius2.completed"
  if [[ -e "${completed}" ]]; then
    echo "unified delta radius2 already complete label=${label}"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "unified delta radius2 starting label=${label} centers=${center_count}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/${candidate_file}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 1 \
    --skip-radius1 \
    --genotype-centers \
    --intensify-centers "${center_count}" \
    --seed "${seed}" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "unified delta radius2 RECORD label=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "unified delta radius2 failed label=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "unified delta radius2 completed label=${label}"
done

echo "unified delta radius2 exhausted without a record"
