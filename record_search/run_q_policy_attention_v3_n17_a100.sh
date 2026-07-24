#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_attention_v3"
dataset="${run_dir}/demonstrations_new_suffix32_deduplicated.npz"
model_dir="${run_dir}/model"
parents=record_search/seeds/n17_q_policy_attention_v3_valid71_parents.json
demonstration_parents=record_search/seeds/n17_parent_walk_q_rich_cut68_g100_g60_g55_g50_best2_valid71_insertions.json
source_model="${search_dir}/n17_q_policy_attention_v2/model/checkpoint_epoch20.pt"

mkdir -p \
  "${run_dir}" \
  "${model_dir}" \
  "${run_dir}/samples" \
  "${run_dir}/near" \
  "${run_dir}/frontier"
cd "${repo_dir}"

parent_count="$(
  "${python_bin}" - "${parents}" <<'PY'
import json
import sys

print(len(json.load(open(sys.argv[1]))))
PY
)"
if [[ "${parent_count}" -lt 1 ]]; then
  echo "attention-v3 parent corpus is empty" >&2
  exit 2
fi

while [[ ! -s "${source_model}" ]]; do
  sleep 30
done

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py build-demonstrations \
    "${dataset}" \
    "${demonstration_parents}" \
    --n 17 \
    --parent-length 71 \
    --commuted-variants 0 \
    --workers 16 \
    --minimum-position 32 \
    --deduplicate-states \
    --seed 402268642
fi

if [[ ! -s "${model_dir}/checkpoint_epoch28.pt" ]]; then
  "${python_bin}" record_search/q_policy_search.py train \
    "${dataset}" \
    "${model_dir}" \
    --device cuda \
    --embed-dim 512 \
    --hidden-dims 512,512 \
    --state-features cardinality,inversion \
    --pooling attention \
    --epochs 28 \
    --save-every 2 \
    --batch-size 128 \
    --learning-rate 0.000006 \
    --policy-weight 1 \
    --grad-clip 10 \
    --resume "${source_model}" \
    --seed 403268642
fi

for cut in 68 66 64; do
  output="${run_dir}/samples/deleted_cut${cut}.json"
  near="${run_dir}/near/deleted_cut${cut}.json"
  frontier="${run_dir}/frontier/deleted_cut${cut}.json"
  if [[ -s "${output}" ]]; then
    echo "n17 attention-v3 Q cut=${cut} already completed"
    continue
  fi
  "${python_bin}" record_search/q_policy_search.py sample \
    "${model_dir}/checkpoint_epoch28.pt" \
    "${output}" \
    "${parents}" \
    --near-output "${near}" \
    --frontier-output "${frontier}" \
    --n 17 \
    --parent-length 71 \
    --record-length 70 \
    --episodes "${parent_count}" \
    --max-steps 70 \
    --prefix-mode parent-grid \
    --prefix-min "${cut}" \
    --prefix-max "${cut}" \
    --prefix-perturb-probability 0 \
    --prefix-deletion-probability 1 \
    --prefix-deletions 1 \
    --parent-commutations 16 \
    --beam-width 64 \
    --beam-actions 8 \
    --beam-score-mode q-value \
    --frontier-per-episode 64 \
    --frontier-limit 32768 \
    --frontier-save-every 256 \
    --stop-at-record-length \
    --device cuda \
    --log-every 16 \
    --seed "$((404268642 + cut))"
done

echo "n17 attention-v3 Q deletion queue exhausted without a record"
