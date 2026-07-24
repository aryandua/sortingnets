#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
parents=record_search/seeds/n17_rl_closed_loop_verified71_parents.json
shards="${1:-4}"
if [[ ! "${shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "shard count must be positive" >&2
  exit 2
fi

cd "${repo_dir}"
episodes="$(
  "${repo_dir}/.venv-rl/bin/python" - "${parents}" <<'PY'
import json
import sys

print(len(json.load(open(sys.argv[1]))))
PY
)"
if [[ "${episodes}" -lt 1 ]]; then
  echo "closed-loop parent corpus is empty" >&2
  exit 2
fi

names=(attention_v2 attention_v3)
epochs=(20 28)
seeds=(423268710 424268710)
for index in "${!names[@]}"; do
  name="${names[index]}"
  epoch="${epochs[index]}"
  seed="${seeds[index]}"
  source_dir="${search_dir}/n17_q_policy_${name}"
  run_dir="record_search/n17_q_policy_${name}_rl_closed_loop"
  mkdir -p \
    "${run_dir}/samples" \
    "${run_dir}/near" \
    "${run_dir}/frontier"

  record_search/run_q_policy_sample_shards.sh \
    "${source_dir}/model/checkpoint_epoch${epoch}.pt" \
    "${run_dir}/samples/deleted_cut68_sharded${shards}.json" \
    "${parents}" \
    "${run_dir}/near/deleted_cut68_sharded${shards}.json" \
    "${run_dir}/frontier/deleted_cut68_sharded${shards}.json" \
    "${episodes}" \
    "${shards}" \
    "${seed}" \
    --trusted-parents \
    --n 17 \
    --parent-length 71 \
    --record-length 70 \
    --max-steps 70 \
    --prefix-mode parent-grid \
    --prefix-min 68 \
    --prefix-max 68 \
    --prefix-perturb-probability 0 \
    --prefix-deletion-probability 1 \
    --prefix-deletions 1 \
    --parent-commutations 16 \
    --beam-width 64 \
    --beam-actions 8 \
    --beam-score-mode q-value \
    --frontier-per-episode 64 \
    --frontier-limit 8192 \
    --frontier-save-every 64 \
    --stop-at-record-length \
    --device cuda \
    --log-every 16
done

echo "n17 attention-v2/v3 closed-loop cut-68 sweeps exhausted"
