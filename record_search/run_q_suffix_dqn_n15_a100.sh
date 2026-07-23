#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n15_q_suffix_dqn"
checkpoint="${search_dir}/n15_q_policy/model/checkpoint_epoch15.pt"
if [[ -s "${run_dir}/latest.pt" ]]; then
  checkpoint="${run_dir}/latest.pt"
fi
mkdir -p "${run_dir}"
cd "${repo_dir}"

exec "${python_bin}" record_search/q_suffix_dqn.py \
  "${checkpoint}" \
  "${run_dir}" \
  record_search/seeds/n15_multilevel_56.json \
  record_search/seeds/n15_parent_walk_promising_latest_56.json \
  --n 15 \
  --parent-length 56 \
  --record-length 55 \
  --episodes 8000 \
  --prefix-min 36 \
  --prefix-max 54 \
  --prefix-perturb-probability 0.5 \
  --prefix-perturbations 1 \
  --max-total-length 56 \
  --failure-penalty 8 \
  --epsilon-start 0.25 \
  --epsilon-end 0.03 \
  --replay-capacity 200000 \
  --replay-seed-cut 36 \
  --batch-size 128 \
  --warmup-updates 500 \
  --updates-per-step 1 \
  --target-update-every 1000 \
  --gamma 1 \
  --learning-rate 0.00003 \
  --anchor-weight 0.25 \
  --conservative-weight 0.01 \
  --frontier-limit 16384 \
  --save-every 100 \
  --log-every 10 \
  --device cuda \
  --seed 231268642
