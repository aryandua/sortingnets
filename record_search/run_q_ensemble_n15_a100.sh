#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n15_q_policy"
primary="${run_dir}/model/checkpoint_epoch12.pt"
ensemble="${run_dir}/model/checkpoint_epoch15.pt"
parents=(
  record_search/seeds/n15_multilevel_56.json
  record_search/seeds/n15_parent_walk_promising_latest_56.json
)
mkdir -p "${run_dir}/samples" "${run_dir}/near" "${run_dir}/frontier"
cd "${repo_dir}"

for cut in 53 50 48; do
  label="ensemble_12_15_cut_${cut}"
  output="${run_dir}/samples/${label}.json"
  if [[ -e "${output}" ]]; then
    continue
  fi
  beam_width=64
  beam_actions=8
  if [[ "${cut}" -eq 53 ]]; then
    beam_width=128
    beam_actions=32
  fi
  "${python_bin}" record_search/q_policy_search.py sample \
    "${primary}" \
    "${output}" \
    "${parents[@]}" \
    --ensemble-checkpoint "${ensemble}" \
    --near-output "${run_dir}/near/${label}.json" \
    --frontier-output "${run_dir}/frontier/${label}.json" \
    --n 15 \
    --parent-length 56 \
    --record-length 55 \
    --episodes 462 \
    --max-steps 56 \
    --prefix-mode parent-grid \
    --prefix-min "${cut}" \
    --prefix-max "${cut}" \
    --prefix-perturb-probability 0 \
    --beam-width "${beam_width}" \
    --beam-actions "${beam_actions}" \
    --frontier-per-episode 64 \
    --frontier-limit 16384 \
    --frontier-save-every 128 \
    --stop-at-record-length \
    --device cuda \
    --log-every 16 \
    --seed "$((227268642 + cut * 7919))"
done
