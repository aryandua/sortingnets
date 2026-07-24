#!/bin/bash
set -u

binary="${1:?GPU binary is required}"
corpus_name="${2:?template corpus filename is required}"
run_tag="${3:?run tag is required}"
seed_base="${4:?seed base is required}"
shards="${5:?shard count is required}"
if [[ ! "${shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "shard count must be positive" >&2
  exit 2
fi

search_dir=/workspace/sortingnets-record-search/record_search
cd "${search_dir}" || exit 1

pids=()
stop_children() {
  if [[ "${#pids[@]}" -gt 0 ]]; then
    kill -TERM "${pids[@]}" 2>/dev/null || true
  fi
}
trap stop_children INT TERM EXIT

for ((shard = 0; shard < shards; ++shard)); do
  ./run_q_guided_radius5_queue.sh \
    "${binary}" "${corpus_name}" "${run_tag}" "${seed_base}" \
    "${shards}" "${shard}" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}"
  child_status=$?
  if [[ "${child_status}" -eq 10 ]]; then
    status=10
    stop_children
  elif [[ "${child_status}" -ne 0 && "${status}" -eq 0 ]]; then
    status="${child_status}"
    stop_children
  fi
done

trap - INT TERM EXIT
exit "${status}"
