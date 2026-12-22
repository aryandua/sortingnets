#!/bin/bash
set -euo pipefail

tag="${1:?SAT run tag is required}"
workers="${2:-4}"
nice_level="${3:-5}"
if [[ "${tag}" == */* ]]; then
  echo "SAT run tag must be a plain filename component" >&2
  exit 2
fi
if ! [[ "${workers}" =~ ^[1-9][0-9]*$ ]]; then
  echo "worker count must be a positive integer" >&2
  exit 2
fi
if ! [[ "${nice_level}" =~ ^[0-9]+$ ]]; then
  echo "nice level must be a nonnegative integer" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
result_root=/workspace/sortingnets-q-extension-results

exec env \
  SORTINGNETS_REPO="${repo_dir}" \
  SORTINGNETS_RESEARCH="${result_root}" \
  SAT_PYTHON="${repo_dir}/.venv-sat/bin/python" \
  Q_EXTENSION_N=16 \
  Q_EXTENSION_LENGTH=59 \
  Q_EXTENSION_RECORD_LENGTH=59 \
  Q_EXTENSION_TAG="${tag}" \
  Q_EXTENSION_WORKERS="${workers}" \
  Q_EXTENSION_NICE="${nice_level}" \
  "${repo_dir}/record_search/run_q_extension_sat_queue.sh"
