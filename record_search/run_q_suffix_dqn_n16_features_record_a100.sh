#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
run_dir="${repo_dir}/record_search/n16_q_suffix_dqn_features_record"
source_model="${repo_dir}/record_search/n16_q_policy_features/model/checkpoint_epoch40.pt"
mkdir -p "${run_dir}"
cd "${repo_dir}"

if [[ ! -s "${source_model}" ]]; then
  echo "feature-aware n16 Q checkpoint is not ready" >&2
  exit 2
fi

exec stdbuf -oL -eL .venv-rl/bin/python \
  record_search/q_suffix_dqn.py \
  "${source_model}" \
  "${run_dir}" \
  record_search/seeds/n16_q_suffix_dqn_episode6200_60.json \
  --n 16 \
  --parent-length 60 \
  --record-length 59 \
  --episodes 10000 \
  --curriculum-episodes 2000 \
  --prefix-min 40 \
  --prefix-max 58 \
  --prefix-perturb-probability 0.20 \
  --prefix-perturbations 1 \
  --prefix-deletion-probability 0.20 \
  --prefix-deletions 1 \
  --parent-commutations 64 \
  --max-total-length 59 \
  --failure-penalty 4 \
  --failure-score-weight 1 \
  --potential-shaping-weight 0.5 \
  --epsilon-start 0.15 \
  --epsilon-end 0.02 \
  --replay-capacity 300000 \
  --replay-seed-cut 40 \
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
  --seed 311268642
