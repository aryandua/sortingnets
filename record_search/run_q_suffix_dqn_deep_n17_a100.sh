#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
source_checkpoint="${search_dir}/n17_q_suffix_dqn_record/latest.pt"
output_dir="${search_dir}/n17_q_suffix_dqn_deep_record"
parents=record_search/seeds/n17_parent_walk_q_rich_cut68_g100_g60_g55_g50_best2_valid71_insertions.json

mkdir -p "${output_dir}"
cd "${repo_dir}"

while [[ ! -s "${source_checkpoint}" ]]; do
  sleep 30
done

exec "${python_bin}" record_search/q_suffix_dqn.py \
  "${source_checkpoint}" \
  "${output_dir}" \
  "${parents}" \
  --n 17 \
  --parent-length 71 \
  --record-length 70 \
  --episodes 12000 \
  --curriculum-episodes 2000 \
  --prefix-min 64 \
  --prefix-max 69 \
  --prefix-perturb-probability 0.15 \
  --prefix-perturbations 1 \
  --prefix-deletion-probability 0.15 \
  --prefix-deletions 1 \
  --parent-commutations 32 \
  --max-total-length 70 \
  --failure-penalty 4 \
  --failure-score-weight 1 \
  --truncated-repair-threshold 2 \
  --potential-shaping-weight 0.5 \
  --epsilon-start 0.20 \
  --epsilon-end 0.02 \
  --replay-capacity 400000 \
  --replay-seed-cut 60 \
  --replay-seed-workers 16 \
  --batch-size 128 \
  --warmup-updates 500 \
  --updates-per-step 1 \
  --target-update-every 1000 \
  --gamma 1 \
  --learning-rate 0.00002 \
  --anchor-weight 0.15 \
  --conservative-weight 0.005 \
  --frontier-limit 32768 \
  --save-every 100 \
  --log-every 10 \
  --reset-training-progress \
  --rollout-anchors \
  --device cuda \
  --seed 405268642
