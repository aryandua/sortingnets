#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${repo_dir}/record_search/n16_q_policy_features"
dataset="${run_dir}/n16_suffix_demonstrations_episode6200.npz"
model_dir="${run_dir}/model"
source_model="${repo_dir}/record_search/n16_q_policy/model/checkpoint_epoch30.pt"
parents=record_search/seeds/n16_q_suffix_dqn_episode6200_novel_60.json
mkdir -p "${model_dir}"
cd "${repo_dir}"

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py \
    build-demonstrations \
    "${dataset}" \
    "${parents}" \
    --n 16 \
    --parent-length 60 \
    --minimum-position 40 \
    --commuted-variants 1 \
    --commutation-attempts 256 \
    --workers 16 \
    --seed 299268642
fi

exec "${python_bin}" record_search/q_policy_search.py train \
  "${dataset}" \
  "${model_dir}" \
  --device cuda \
  --embed-dim 512 \
  --hidden-dims 512,512 \
  --state-features cardinality,inversion \
  --epochs 40 \
  --save-every 10 \
  --batch-size 64 \
  --learning-rate 0.00003 \
  --policy-weight 1 \
  --resume "${source_model}" \
  --seed 300268642
