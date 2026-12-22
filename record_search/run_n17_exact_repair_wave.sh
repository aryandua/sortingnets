#!/bin/bash
set -u

pivot_corpus="${1:?pivot corpus filename is required}"
template_corpus="${2:?ranked template corpus filename is required}"
run_tag="${3:?run tag is required}"
pivot_seed="${4:?pivot seed is required}"
targeted_seed="${5:?targeted seed is required}"
targeted_shards="${6:-4}"
if [[ "${pivot_corpus}" == */* ||
      "${template_corpus}" == */* ||
      "${run_tag}" == */* ]]; then
  echo "corpus names and run tag must be plain filename components" >&2
  exit 2
fi
if [[ ! "${targeted_shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "targeted shard count must be positive" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
paused_pids="/tmp/${run_tag}_exact_paused.$$.pids"

# Lock before pausing a competing learner. Otherwise a learner that already
# owns this lock can be stopped indefinitely while this process waits for the
# lock that only the stopped process can release.
if [[ "${SORTINGNETS_GPU_LOCK_HELD:-0}" != 1 ]]; then
  exec 9> /tmp/sortingnets_a100_exclusive.lock
  flock -x 9
  export SORTINGNETS_GPU_LOCK_HELD=1
fi

: > "${paused_pids}"
while read -r pid stat args; do
  if [[ "${stat}" != T* ]] &&
      { [[ "${args}" == *"q_policy_search.py sample"* ]] ||
        [[ "${args}" == *"q_suffix_dqn.py"* ]] ||
        { [[ "${args}" == *"/SorterHunter/SorterHunter"* ]] &&
          { [[ "${args}" == *"/n15_"* ]] ||
            [[ "${args}" == *"/n16_"* ]]; }; }; }; then
    echo "${pid}" >> "${paused_pids}"
  fi
done < <(ps -eo pid=,stat=,args=)

while read -r pid; do
  kill -STOP "${pid}" 2>/dev/null || true
done < "${paused_pids}"

resume_learned_searches() {
  while read -r pid; do
    kill -CONT "${pid}" 2>/dev/null || true
  done < "${paused_pids}"
  rm -f "${paused_pids}"
}
trap resume_learned_searches EXIT

cd "${search_dir}" || exit 1

./run_radius2_pivot_search.sh \
  gpu_search_n17 \
  "${pivot_corpus}" \
  "${run_tag}_radius2_pivots64_f32" \
  "${pivot_seed}" \
  > "/var/log/portal/sortingnets_${run_tag}_radius2_pivots64_f32.log" \
  2>&1
status=$?

if [[ "${status}" -eq 0 ]]; then
  ./run_targeted_radius2_shards.sh \
    gpu_search_n17 \
    "${template_corpus}" \
    "${run_tag}_targeted_radius2_top16" \
    "${targeted_seed}" \
    "${targeted_shards}" \
    > "/var/log/portal/sortingnets_${run_tag}_targeted_radius2_top16.log" \
    2>&1
  status=$?
fi

exit "${status}"
