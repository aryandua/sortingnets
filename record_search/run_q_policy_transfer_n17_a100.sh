#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_transfer"
dataset="${run_dir}/demonstrations_suffix32.npz"
model_dir="${run_dir}/model"
source_model="${search_dir}/n16_q_policy_features/model/checkpoint_epoch40.pt"

mkdir -p "${run_dir}" "${model_dir}"
cd "${repo_dir}"

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py build-demonstrations \
    "${dataset}" \
    record_search/seeds/n17_71.json \
    --n 17 \
    --parent-length 71 \
    --commuted-variants 4096 \
    --commutation-attempts 256 \
    --workers 16 \
    --minimum-position 32 \
    --scalar-parents \
    --seed 323268642
fi

exec "${python_bin}" record_search/q_policy_search.py train \
  "${dataset}" \
  "${model_dir}" \
  --device cuda \
  --embed-dim 384 \
  --hidden-dims 512,512 \
  --state-features cardinality,inversion \
  --epochs 20 \
  --save-every 5 \
  --batch-size 128 \
  --learning-rate 0.0001 \
  --policy-weight 1 \
  --grad-clip 10 \
  --resume "${source_model}" \
  --seed 324268642
