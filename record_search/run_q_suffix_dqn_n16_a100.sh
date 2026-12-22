#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n16_q_suffix_dqn"
checkpoint="${search_dir}/n16_q_policy/model/checkpoint_epoch10.pt"
if [[ -s "${run_dir}/latest.pt" ]]; then
  checkpoint="${run_dir}/latest.pt"
fi
mkdir -p "${run_dir}"
cd "${repo_dir}"

exec "${python_bin}" record_search/q_suffix_dqn.py \
  "${checkpoint}" \
  "${run_dir}" \
  record_search/seeds/n16_snapshot_60.json \
  --n 16 \
  --parent-length 60 \
  --record-length 59 \
  --episodes 8000 \
  --prefix-min 40 \
  --prefix-max 58 \
  --prefix-perturb-probability 0.5 \
  --prefix-perturbations 1 \
  --max-total-length 60 \
  --failure-penalty 8 \
  --epsilon-start 0.25 \
  --epsilon-end 0.03 \
  --replay-capacity 200000 \
  --replay-seed-cut 40 \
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
  --seed 236268642
