#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
result_root=/workspace/sortingnets-q-extension-results
tag=n15_q_perturbed15_cut52_suffix55

exec env \
  SORTINGNETS_REPO="${repo_dir}" \
  SORTINGNETS_RESEARCH="${result_root}" \
  SAT_PYTHON="${repo_dir}/.venv-sat/bin/python" \
  Q_EXTENSION_LENGTH=55 \
  Q_EXTENSION_TAG="${tag}" \
  Q_EXTENSION_WORKERS=8 \
  Q_EXTENSION_NICE=5 \
  "${repo_dir}/record_search/run_q_extension_sat_queue.sh"
