#!/bin/bash
set -u

if [[ "$#" -lt 1 ]]; then
  echo "a command is required" >&2
  exit 2
fi

paused_pids="/tmp/sortingnets_paused_learners.$$.pids"
: > "${paused_pids}"
while read -r pid stat args; do
  if [[ "${stat}" != T* ]] &&
      { [[ "${args}" == *"q_policy_search.py sample"* ]] ||
        [[ "${args}" == *"q_suffix_dqn.py"* ]]; }; then
    echo "${pid}" >> "${paused_pids}"
  fi
done < <(ps -eo pid=,stat=,args=)

while read -r pid; do
  kill -STOP "${pid}" 2>/dev/null || true
done < "${paused_pids}"

resume_learners() {
  while read -r pid; do
    kill -CONT "${pid}" 2>/dev/null || true
  done < "${paused_pids}"
  rm -f "${paused_pids}"
}
trap resume_learners EXIT

"$@"
