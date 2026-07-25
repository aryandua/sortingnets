#!/bin/bash
set -u

if [[ "$#" -lt 1 ]]; then
  echo "a command is required" >&2
  exit 2
fi

# Acquire the shared GPU lock before inspecting or pausing learners.  A
# competing wrapper may already hold the lock on behalf of a policy sampler;
# stopping that sampler while blocking here would prevent the lock holder
# from ever finishing.
if [[ "${SORTINGNETS_GPU_LOCK_HELD:-0}" != 1 ]]; then
  exec 9> /tmp/sortingnets_a100_exclusive.lock
  flock -x 9
  export SORTINGNETS_GPU_LOCK_HELD=1
fi

paused_pids="/tmp/sortingnets_paused_gpu_searches.$$.pids"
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

resume_gpu_searches() {
  while read -r pid; do
    kill -CONT "${pid}" 2>/dev/null || true
  done < "${paused_pids}"
  rm -f "${paused_pids}"
}
trap resume_gpu_searches EXIT

"$@"
