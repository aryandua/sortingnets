#!/bin/bash
set -uo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
queue_dir="${search_dir}/n14_contraction_queue"
mkdir -p "${queue_dir}"
cd "${search_dir}"

child_pid=
stop_child() {
  if [[ -n "${child_pid}" ]]; then
    kill -TERM "${child_pid}" 2>/dev/null || true
    wait "${child_pid}" 2>/dev/null || true
  fi
  exit 0
}
trap stop_child TERM INT

run_contraction() {
  label=$1
  source=$2
  block=$3
  run_dir="${queue_dir}/${label}"
  completed="${run_dir}/contraction.completed"
  if [[ -e "${completed}" ]]; then
    echo "contraction queue ${label} already complete"
    return 0
  fi

  mkdir -p "${run_dir}"
  echo "contraction queue starting ${label} block=${block}"
  stdbuf -oL -eL ./gpu_search \
    --seeds "${source}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --contract-block "${block}" \
    --seed "$((147000000 + block * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "contraction queue RECORD ${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "contraction queue failed ${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "contraction queue completed ${label}"
}

# This is 344 * 49 * 91^2 = 139,567,096 exact candidates. Mirrored
# sources need not be repeated because contraction commutes with mirroring.
run_contraction \
  multilevel_3to2 \
  "${search_dir}/seeds/n14_multilevel_51.json" \
  3

# A 4-to-3 scan is much larger, so target one representative valid parent
# for each of the distinct best deletion-defect basins first.
for basin in $(seq -w 0 12); do
  run_contraction \
    "basin_${basin}_4to3" \
    "${search_dir}/seeds/n14_basin${basin}_parent_51.json" \
    4
done

echo "contraction queue exhausted without a record"
