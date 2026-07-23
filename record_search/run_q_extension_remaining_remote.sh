#!/bin/bash
set -euo pipefail

length="${1:-}"
if [[ "${length}" != 55 && "${length}" != 56 ]]; then
  echo "usage: $0 {55|56}" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
result_root=/workspace/sortingnets-q-extension-results
tag="n15_q_extension${length}_remaining"
workers=4
if [[ "${length}" -eq 55 ]]; then
  workers=8
fi

exec env \
  SORTINGNETS_REPO="${repo_dir}" \
  SORTINGNETS_RESEARCH="${result_root}" \
  SAT_PYTHON="${repo_dir}/.venv-sat/bin/python" \
  Q_EXTENSION_LENGTH="${length}" \
  Q_EXTENSION_TAG="${tag}" \
  Q_EXTENSION_WORKERS="${workers}" \
  Q_EXTENSION_NICE=10 \
  "${repo_dir}/record_search/run_q_extension_sat_queue.sh"
