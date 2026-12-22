#!/bin/bash
set -euo pipefail

source_checkpoint="${1:?source Q checkpoint is required}"
replay_seed_dataset="${2:?replay seed dataset is required}"
parent_corpus="${3:?verified size-71 parent corpus filename is required}"
run_label="${4:?run label is required}"
episodes="${5:-12000}"
seed="${6:-523268642}"
if [[ "${source_checkpoint}" == /* || "${source_checkpoint}" == *".."* ||
      "${replay_seed_dataset}" == /* ||
      "${replay_seed_dataset}" == *".."* ||
      "${parent_corpus}" == */* || "${run_label}" == */* ||
      ! "${episodes}" =~ ^[1-9][0-9]*$ ||
      ! "${seed}" =~ ^[0-9]+$ ]]; then
  echo "checkpoint/dataset must be repository-relative; corpus/tag must be plain" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
python_bin="${repo_dir}/.venv-rl/bin/python"
parents="record_search/seeds/${parent_corpus}"
output_dir="record_search/n17_q_suffix_dqn_${run_label}"

cd "${repo_dir}"
if [[ ! -s "${source_checkpoint}" ||
      ! -s "${replay_seed_dataset}" ||
      ! -s "${parents}" ]]; then
  echo "checkpoint, replay dataset, or verified parent corpus is missing" >&2
  exit 2
fi
mkdir -p "${output_dir}"

exec "${python_bin}" record_search/q_suffix_dqn.py \
  "${source_checkpoint}" \
  "${output_dir}" \
  "${parents}" \
  --trusted-parents \
  --n 17 \
  --parent-length 71 \
  --record-length 70 \
  --episodes "${episodes}" \
  --curriculum-episodes 2000 \
  --prefix-min 64 \
  --prefix-max 69 \
  --prefix-perturb-probability 0.25 \
  --prefix-perturbations 1 \
  --prefix-deletion-probability 0.25 \
  --prefix-deletions 1 \
  --parent-commutations 32 \
  --max-total-length 70 \
  --failure-penalty 4 \
  --failure-score-weight 1 \
  --truncated-repair-threshold 2 \
  --potential-shaping-weight 0.5 \
  --epsilon-start 0.20 \
  --epsilon-end 0.02 \
  --exploration-top-k 16 \
  --replay-capacity 400000 \
  --online-replay-repeats 4 \
  --near-frontier-replay-threshold 4 \
  --near-frontier-replay-repeats 4 \
  --near-frontier-sample-fraction 0.5 \
  --near-frontier-replay-capacity 100000 \
  --replay-seed-cut 64 \
  --replay-seed-dataset "${replay_seed_dataset}" \
  --replay-seed-dataset-repeats 2500 \
  --replay-seed-workers 16 \
  --batch-size 128 \
  --warmup-updates 750 \
  --updates-per-step 1 \
  --target-update-every 1000 \
  --gamma 1 \
  --learning-rate 0.000015 \
  --anchor-weight 0.15 \
  --conservative-weight 0.005 \
  --frontier-per-mask 4 \
  --frontier-limit 32768 \
  --save-every 100 \
  --log-every 10 \
  --reset-training-progress \
  --rollout-anchors \
  --device cuda \
  --seed "${seed}"
