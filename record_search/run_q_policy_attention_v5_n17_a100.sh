#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_attention_v5"
dataset="${run_dir}/demonstrations_post1059_feedback23682_suffix32_deduplicated.npz"
model_dir="${run_dir}/model"
demonstration_parents="${search_dir}/seeds/n17_q_policy_post1059_feedback_delta23682_verified71_parents.json"
source_model="${search_dir}/n17_q_policy_attention_v4/model/best_validation.pt"

mkdir -p "${run_dir}" "${model_dir}"
cd "${repo_dir}"

parent_count="$(
  "${python_bin}" - "${demonstration_parents}" <<'PY'
import json
import sys

print(len(json.load(open(sys.argv[1]))))
PY
)"
if [[ "${parent_count}" -ne 23682 ]]; then
  echo "attention-v5 expected exactly 23,682 demonstration parents" >&2
  exit 2
fi
if [[ ! -s "${source_model}" ]]; then
  echo "validated attention-v4 source checkpoint is missing" >&2
  exit 2
fi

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
    --seed 493268642
fi

if [[ ! -s "${model_dir}/checkpoint_epoch44.pt" ]]; then
  "${python_bin}" record_search/q_policy_search.py train \
    "${dataset}" \
    "${model_dir}" \
    --device cuda \
    --embed-dim 512 \
    --hidden-dims 512,512 \
    --state-features cardinality,inversion \
    --pooling attention \
    --epochs 44 \
    --save-every 2 \
    --batch-size 128 \
    --learning-rate 0.000004 \
    --policy-weight 1 \
    --validation-fraction 0.05 \
    --grad-clip 10 \
    --resume "${source_model}" \
    --seed 494268642
fi

echo "n17 attention-v5 incremental policy training complete"
