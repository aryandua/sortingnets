#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
output_dir="${search_dir}/n64_q_cegis_v1"
checkpoint="${output_dir}/latest.pt"
python_bin="${repo_dir}/.venv-rl/bin/python"
log=/var/log/portal/sortingnets_n64_q_cegis_v1.log

mkdir -p "${output_dir}"
cd "${repo_dir}"

arguments=(
  record_search/large_n_q_cegis.py
  record_search/seeds/n64_best_known_size521_depth21.json
  record_search/candidates/n64_size520_single_deletion_census.json
  record_search/n64_q_cegis_v1
  --population 8192
  --elites 256
  --generations 20000
  --replay-capacity 40000
  --batch-size 256
  --updates-per-generation 8
  --target-update-every 25
  --learning-rate 0.0003
  --gamma 0.90
  --epsilon-start 0.35
  --epsilon-end 0.03
  --temperature-start 1.75
  --temperature-end 0.30
  --exploration-top-k 96
  --macro-mutation-fraction 0.25
  --macro-mutations 3
  --sat-every 5
  --sat-candidates 16
  --sat-counterexamples 32
  --counterexample-capacity 131072
  --anchor-counterexamples 65536
  --save-every 10
  --log-every 1
  --solver cadical195
  --verification-solver kissat404
  --seed-value 6400521
  --device cuda
)
if [[ -s "${checkpoint}" ]]; then
  arguments+=(--resume "${checkpoint}")
fi

export TORCH_EXTENSIONS_DIR=/workspace/.cache/torch_extensions
export MAX_JOBS=8

set +e
record_search/run_with_paused_learners.sh \
  "${python_bin}" "${arguments[@]}" >> "${log}" 2>&1
status=$?
set -e

if [[ "${status}" -eq 10 ]] ||
    grep -q "LARGE-N RECORD CANDIDATE FOUND" "${log}"; then
  echo "n=64 record marker present"
  exit 10
fi
exit "${status}"
