#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_rich"
dataset="${run_dir}/demonstrations_suffix32.npz"
model_dir="${run_dir}/model"
parents=record_search/seeds/n17_parent_walk_q_transfer_g75_valid71_parents.json
source_model="${search_dir}/n17_q_policy_transfer/model/checkpoint_epoch20.pt"

mkdir -p \
  "${run_dir}" \
  "${model_dir}" \
  "${run_dir}/samples" \
  "${run_dir}/near" \
  "${run_dir}/frontier"
cd "${repo_dir}"

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py build-demonstrations \
    "${dataset}" \
    "${parents}" \
    --n 17 \
    --parent-length 71 \
    --commuted-variants 0 \
    --workers 16 \
    --minimum-position 32 \
    --seed 329268642
fi

while [[ ! -s "${source_model}" ]]; do
  sleep 30
done

if [[ ! -s "${model_dir}/checkpoint_epoch30.pt" ]]; then
  "${python_bin}" record_search/q_policy_search.py train \
    "${dataset}" \
    "${model_dir}" \
    --device cuda \
    --embed-dim 512 \
    --hidden-dims 512,512 \
    --state-features cardinality,inversion \
    --epochs 30 \
    --save-every 5 \
    --batch-size 128 \
    --learning-rate 0.00005 \
    --policy-weight 1 \
    --grad-clip 10 \
    --resume "${source_model}" \
    --seed 330268642
fi

for cut in 68 66 64; do
  output="${run_dir}/samples/deleted_cut${cut}.json"
  near="${run_dir}/near/deleted_cut${cut}.json"
  frontier="${run_dir}/frontier/deleted_cut${cut}.json"
  if [[ -s "${output}" ]]; then
    echo "n17 rich-Q cut=${cut} already completed"
    continue
  fi
  "${python_bin}" record_search/q_policy_search.py sample \
    "${model_dir}/checkpoint_epoch30.pt" \
    "${output}" \
    "${parents}" \
    --near-output "${near}" \
    --frontier-output "${frontier}" \
    --n 17 \
    --parent-length 71 \
    --record-length 70 \
    --episodes 7060 \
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
    --frontier-save-every 128 \
    --stop-at-record-length \
    --device cuda \
    --log-every 16 \
    --seed "$((331268642 + cut))"
done

echo "n17 rich-Q deletion queue exhausted without a record"
