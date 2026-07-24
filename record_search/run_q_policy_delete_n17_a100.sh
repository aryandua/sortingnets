#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_delete"
model="${search_dir}/n17_q_policy_transfer/model/latest.pt"
parent=record_search/seeds/n17_71.json

mkdir -p "${run_dir}/samples" "${run_dir}/near" "${run_dir}/frontier"
cd "${repo_dir}"

for cut in 68 66 64; do
  output="${run_dir}/samples/deleted_cut${cut}.json"
  near="${run_dir}/near/deleted_cut${cut}.json"
  frontier="${run_dir}/frontier/deleted_cut${cut}.json"
  if [[ -s "${output}" ]]; then
    echo "n17 transferred-Q cut=${cut} already completed"
    continue
  fi
  "${python_bin}" record_search/q_policy_search.py sample \
    "${model}" \
    "${output}" \
    "${parent}" \
    --near-output "${near}" \
    --frontier-output "${frontier}" \
    --n 17 \
    --parent-length 71 \
    --record-length 70 \
    --episodes 4096 \
    --max-steps 70 \
    --prefix-mode parent-grid \
    --prefix-min "${cut}" \
    --prefix-max "${cut}" \
    --prefix-perturb-probability 0 \
    --prefix-deletion-probability 1 \
    --prefix-deletions 1 \
    --parent-commutations 64 \
    --beam-width 64 \
    --beam-actions 8 \
    --beam-score-mode q-value \
    --frontier-per-episode 64 \
    --frontier-limit 32768 \
    --frontier-save-every 128 \
    --stop-at-record-length \
    --device cuda \
    --log-every 16 \
    --seed "$((325268642 + cut))"
done

echo "n17 transferred-Q deletion queue exhausted without a record"
