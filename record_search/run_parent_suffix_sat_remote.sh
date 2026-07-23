#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
result_root=/workspace/sortingnets-q-extension-results

exec env \
  SORTINGNETS_REPO="${repo_dir}" \
  SORTINGNETS_RESEARCH="${result_root}" \
  SAT_PYTHON="${repo_dir}/.venv-sat/bin/python" \
  Q_EXTENSION_LENGTH=55 \
  Q_EXTENSION_TAG=n15_parent_suffix55 \
  Q_EXTENSION_WORKERS=4 \
  Q_EXTENSION_NICE=10 \
  "${repo_dir}/record_search/run_q_extension_sat_queue.sh"
