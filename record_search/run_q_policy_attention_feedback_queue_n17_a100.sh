#!/bin/bash
set -euo pipefail

shards="${1:-4}"
shift || true
if [[ ! "${shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "shard count must be positive" >&2
  exit 2
fi
if [[ "$#" -lt 1 ]]; then
  echo "at least one PARENT_CORPUS:RUN_LABEL job is required" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
cd "${repo_dir}"

for job in "$@"; do
  parent_corpus="${job%%:*}"
  run_label="${job#*:}"
  if [[ "${parent_corpus}" == "${job}" ||
        -z "${parent_corpus}" || -z "${run_label}" ||
        "${parent_corpus}" == */* || "${run_label}" == */* ]]; then
    echo "invalid feedback job: ${job}" >&2
    exit 2
  fi
  if [[ ! -s "record_search/seeds/${parent_corpus}" ]]; then
    echo "missing feedback parent corpus: ${parent_corpus}" >&2
    exit 2
  fi

  log="/var/log/portal/sortingnets_n17_q_policy_attention_${run_label}.log"
  echo "feedback queue starting ${parent_corpus}:${run_label}"
  bash record_search/run_q_policy_attention_feedback_n17_a100.sh \
    "${parent_corpus}" "${run_label}" "${shards}" 68 \
    > "${log}" 2>&1
  echo "feedback queue completed ${parent_corpus}:${run_label}"
done

echo "n17 attention feedback queue exhausted"
