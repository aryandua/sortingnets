#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
checkpoint="${search_dir}/n17_q_policy_transfer/model/checkpoint_epoch5.pt"
output_dir="${search_dir}/n17_q_suffix_dqn_record"
parents=record_search/seeds/n17_parent_walk_q_transfer_g75_valid71_parents.json

cd "${repo_dir}"
while [[ ! -s "${checkpoint}" ]]; do
  sleep 30
done

exec "${python_bin}" record_search/q_suffix_dqn.py \
  "${checkpoint}" \
  "${output_dir}" \
  "${parents}" \
  --n 17 \
  --parent-length 71 \
  --record-length 70 \
  --episodes 10000 \
  --curriculum-episodes 2500 \
  --prefix-min 48 \
  --prefix-max 69 \
  --prefix-perturb-probability 0.20 \
  --prefix-perturbations 1 \
  --prefix-deletion-probability 0.20 \
  --prefix-deletions 1 \
  --parent-commutations 32 \
  --max-total-length 70 \
  --failure-penalty 4 \
  --failure-score-weight 1 \
  --truncated-repair-threshold 2 \
  --potential-shaping-weight 0.5 \
  --epsilon-start 0.15 \
  --epsilon-end 0.02 \
  --replay-capacity 400000 \
  --replay-seed-cut 48 \
  --replay-seed-workers 16 \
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
  --seed 336268642
