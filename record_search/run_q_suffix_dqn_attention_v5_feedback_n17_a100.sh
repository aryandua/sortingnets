#!/bin/bash
set -euo pipefail

parent_corpus="${1:?verified size-71 parent corpus filename is required}"
run_label="${2:?run label is required}"
episodes="${3:-12000}"
if [[ "${parent_corpus}" == */* || "${run_label}" == */* ||
      ! "${episodes}" =~ ^[1-9][0-9]*$ ]]; then
  echo "corpus/tag must be plain and episodes must be positive" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
python_bin="${repo_dir}/.venv-rl/bin/python"
source_checkpoint=record_search/n17_q_policy_attention_v5/model/best_validation.pt
replay_seed_dataset=record_search/n17_q_policy_attention_v5/demonstrations_post1059_feedback23682_suffix32_deduplicated.npz
parents="record_search/seeds/${parent_corpus}"
output_dir="record_search/n17_q_suffix_dqn_attention_v5_${run_label}"

cd "${repo_dir}"
if [[ ! -s "${source_checkpoint}" || ! -s "${replay_seed_dataset}" ||
      ! -s "${parents}" ]]; then
  echo "validated v5 checkpoint, replay dataset, or parent corpus is missing" >&2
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
  --seed 503268642
