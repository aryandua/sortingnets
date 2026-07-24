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
corpus="${repo_dir}/record_search/candidates/${tag}_templates.json"
report_dir="${result_root}/sat_reports/${tag}"
summary="${repo_dir}/record_search/exact_results/${tag}_sat_cegis_summary.json"

set +e
env \
  SORTINGNETS_REPO="${repo_dir}" \
  SORTINGNETS_RESEARCH="${result_root}" \
  SAT_PYTHON="${repo_dir}/.venv-sat/bin/python" \
  Q_EXTENSION_N=17 \
  Q_EXTENSION_LENGTH=70 \
  Q_EXTENSION_RECORD_LENGTH=70 \
  Q_EXTENSION_TAG="${tag}" \
  Q_EXTENSION_WORKERS="${workers}" \
  Q_EXTENSION_NICE="${nice_level}" \
  "${repo_dir}/record_search/run_q_extension_sat_queue.sh"
queue_status=$?
set -e
if [[ "${queue_status}" -ne 0 ]]; then
  exit "${queue_status}"
fi

"${repo_dir}/.venv-sat/bin/python" \
  "${repo_dir}/record_search/consolidate_sat_reports.py" \
  "${corpus}" \
  "${report_dir}" \
  "${summary}"
