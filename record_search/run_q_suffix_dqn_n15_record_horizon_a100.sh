#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
run_dir="${repo_dir}/record_search/n15_q_suffix_dqn_record_horizon"
source_run="${repo_dir}/record_search/n15_q_suffix_dqn"
mkdir -p "${run_dir}"
cd "${repo_dir}"

exec stdbuf -oL -eL .venv-rl/bin/python \
  record_search/q_suffix_dqn.py \
  "${source_run}/latest.pt" \
  "${run_dir}" \
  record_search/seeds/n15_multilevel_56.json \
  record_search/seeds/n15_parent_walk_promising_latest_56.json \
  record_search/seeds/n15_q_suffix_dqn_episode6000_56.json \
  --n 15 \
  --parent-length 56 \
  --record-length 55 \
  --episodes 16000 \
  --curriculum-episodes 3000 \
  --prefix-min 28 \
  --prefix-max 54 \
  --prefix-perturb-probability 0.65 \
  --prefix-perturbations 2 \
  --prefix-deletion-probability 0.65 \
  --prefix-deletions 1 \
  --parent-commutations 32 \
  --max-total-length 55 \
  --failure-penalty 4 \
  --failure-score-weight 1 \
  --potential-shaping-weight 0.5 \
  --epsilon-start 0.45 \
  --epsilon-end 0.06 \
  --replay-capacity 300000 \
  --replay-seed-cut 28 \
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
  --reset-training-progress \
  --rollout-anchors \
  --device cuda \
  --seed 277268642
