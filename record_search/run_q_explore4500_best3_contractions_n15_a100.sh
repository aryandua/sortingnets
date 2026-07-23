#!/bin/bash
set -uo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
queue_dir="${search_dir}/n15_q_suffix_dqn_explore4500_best3_contractions"
source_corpus="${search_dir}/candidates/n15_q_suffix_dqn_explore_episode4500_best3_56.json"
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
  block=$1
  run_dir="${queue_dir}/block${block}"
  completed="${run_dir}/contraction.completed"
  if [[ -e "${completed}" ]]; then
    echo "Q-best3 contraction block=${block} already complete"
    return 0
  fi

  mkdir -p "${run_dir}"
  echo "Q-best3 contraction starting block=${block}"
  stdbuf -oL -eL ./gpu_search_n15 \
    --seeds "${source_corpus}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --contract-block "${block}" \
    --seed "$((274268642 + block))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "Q-BEST3 CONTRACTION RECORD block=${block}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "Q-best3 contraction failed block=${block} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "Q-best3 contraction completed block=${block}"
}

run_contraction 2
run_contraction 3
run_contraction 4
echo "Q-best3 contraction queue exhausted without a record"
