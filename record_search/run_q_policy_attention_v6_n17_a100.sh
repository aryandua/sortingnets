#!/bin/bash
set -euo pipefail

parent_corpus="${1:?verified size-71 feedback corpus filename is required}"
if [[ "${parent_corpus}" == */* ]]; then
  echo "parent corpus must be a plain filename component" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_attention_v6"
incremental_dataset="${run_dir}/demonstrations_hybrid_feedback_suffix32_deduplicated.npz"
dataset="${run_dir}/demonstrations_post_dqn_hybrid_suffix32_deduplicated.npz"
model_dir="${run_dir}/model"
parents="${search_dir}/seeds/${parent_corpus}"
base_dataset="${search_dir}/n17_q_policy_attention_v5/demonstrations_post1059_feedback23682_suffix32_deduplicated.npz"
source_model="${search_dir}/n17_q_policy_attention_v5/model/best_validation.pt"

mkdir -p "${run_dir}" "${model_dir}"
cd "${repo_dir}"
for required in "${parents}" "${base_dataset}" "${source_model}"; do
  if [[ ! -s "${required}" ]]; then
    echo "required attention-v6 input is missing: ${required}" >&2
    exit 3
  fi
done

if [[ ! -s "${incremental_dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py build-demonstrations \
    "${incremental_dataset}" \
    "${parents}" \
    --n 17 \
    --parent-length 71 \
    --commuted-variants 0 \
    --workers 16 \
    --trajectory-batch-size 64 \
    --minimum-position 32 \
    --deduplicate-states \
    --trusted-parents \
    --seed 517268642
fi

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/merge_q_policy_datasets.py \
    "${dataset}" \
    "${base_dataset}" \
    "${incremental_dataset}"
fi

if [[ ! -s "${model_dir}/checkpoint_epoch64.pt" ]]; then
  "${python_bin}" record_search/q_policy_search.py train \
    "${dataset}" \
    "${model_dir}" \
    --device cuda \
    --embed-dim 512 \
    --hidden-dims 512,512 \
    --state-features cardinality,inversion \
    --pooling attention \
    --epochs 64 \
    --save-every 2 \
    --batch-size 128 \
    --learning-rate 0.000002 \
    --policy-weight 1 \
    --validation-fraction 0.05 \
    --grad-clip 10 \
    --resume "${source_model}" \
    --seed 518268642
fi

echo "n17 attention-v6 incremental policy training complete"
