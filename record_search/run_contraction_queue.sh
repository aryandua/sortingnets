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
  binary=$2
  source=$3
  block=$4
  run_dir="${queue_dir}/${label}"
  completed="${run_dir}/contraction.completed"
  if [[ -e "${completed}" ]]; then
    echo "contraction queue ${label} already complete"
    return 0
  fi

  mkdir -p "${run_dir}"
  echo "contraction queue starting ${label} block=${block}"
  stdbuf -oL -eL "${binary}" \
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

# This is 344 * 49 * 91^2 = 139,584,536 exact candidates. Mirrored
# sources need not be repeated because contraction commutes with mirroring.
run_contraction \
  multilevel_3to2 \
  ./gpu_search \
  "${search_dir}/seeds/n14_multilevel_51.json" \
  3

# The same exact neighborhood is inexpensive for the other open-size targets.
run_contraction \
  n13_multilevel_3to2 \
  ./gpu_search_n13 \
  "${search_dir}/seeds/n13_multilevel_45.json" \
  3
run_contraction \
  n15_multilevel_3to2 \
  ./gpu_search_n15 \
  "${search_dir}/seeds/n15_multilevel_56.json" \
  3
run_contraction \
  n16_snapshot_3to2 \
  ./gpu_search_n16 \
  "${search_dir}/seeds/n16_snapshot_60.json" \
  3

# Periodic CPU snapshots continue growing while the queue runs. These
# verified set differences cover only parents absent from the previous
# multilevel scan.
run_contraction \
  n13_increment_3to2 \
  ./gpu_search_n13 \
  "${search_dir}/seeds/n13_increment_45.json" \
  3
run_contraction \
  n14_increment_3to2 \
  ./gpu_search \
  "${search_dir}/seeds/n14_increment_51.json" \
  3
run_contraction \
  n15_increment_3to2 \
  ./gpu_search_n15 \
  "${search_dir}/seeds/n15_increment_56.json" \
  3
run_contraction \
  n16_increment_3to2 \
  ./gpu_search_n16 \
  "${search_dir}/seeds/n16_increment_60.json" \
  3

run_contraction \
  n13_increment2_3to2 \
  ./gpu_search_n13 \
  "${search_dir}/seeds/n13_increment2_45.json" \
  3
run_contraction \
  n14_increment2_3to2 \
  ./gpu_search \
  "${search_dir}/seeds/n14_increment2_51.json" \
  3
run_contraction \
  n15_increment2_3to2 \
  ./gpu_search_n15 \
  "${search_dir}/seeds/n15_increment2_56.json" \
  3
run_contraction \
  n16_increment2_3to2 \
  ./gpu_search_n16 \
  "${search_dir}/seeds/n16_increment2_60.json" \
  3

# A 4-to-3 scan is much larger, so target one representative valid parent
# for each of the distinct best deletion-defect basins first. Basin 13 is
# the new low-side mask contributed by the expanded multilevel corpus; its
# mirror is covered by the same scan.
for basin in $(seq -w 0 13); do
  run_contraction \
    "basin_${basin}_4to3" \
    ./gpu_search \
    "${search_dir}/seeds/n14_basin${basin}_parent_51.json" \
    4
done

# The 731-parent refresh contributes thirteen further exact parent
# genotypes among its best deletion basins. They are distinct from all
# individually queued parents even when a failure mask is not new.
run_contraction \
  expanded_basin_parents_4to3 \
  ./gpu_search \
  "${search_dir}/seeds/n14_expanded_basin_parents_51.json" \
  4

# The next independently verified refresh adds seven failure masks that
# were absent from both earlier deletion-basin collections.  Scan the
# corresponding seven new parent genotypes exactly as one compact batch.
run_contraction \
  refresh2_new_mask_parents_4to3 \
  ./gpu_search \
  "${search_dir}/seeds/n14_refresh2_new_mask_parents_51.json" \
  4

echo "contraction queue exhausted without a record"
