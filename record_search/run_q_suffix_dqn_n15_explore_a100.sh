#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n15_q_suffix_dqn_explore"
checkpoint="${search_dir}/n15_q_policy/model/checkpoint_epoch20.pt"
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
  record_search/seeds/n15_q_suffix_dqn_episode600_56.json \
  --n 15 \
  --parent-length 56 \
  --record-length 55 \
  --episodes 10000 \
  --prefix-min 30 \
  --prefix-max 52 \
  --prefix-perturb-probability 0.8 \
  --prefix-perturbations 2 \
  --max-total-length 56 \
  --failure-penalty 4 \
  --failure-score-weight 1 \
  --truncated-repair-threshold 16 \
  --epsilon-start 0.5 \
  --epsilon-end 0.08 \
  --replay-capacity 300000 \
  --replay-seed-cut 30 \
  --batch-size 128 \
  --warmup-updates 750 \
  --updates-per-step 1 \
  --target-update-every 1000 \
  --gamma 1 \
  --learning-rate 0.00003 \
  --anchor-weight 0.15 \
  --conservative-weight 0.005 \
  --frontier-limit 32768 \
  --save-every 100 \
  --log-every 10 \
  --device cuda \
  --seed 240268642
