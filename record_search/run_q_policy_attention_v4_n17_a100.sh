#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n17_q_policy_attention_v4"
dataset="${run_dir}/demonstrations_post703_suffix32_deduplicated.npz"
model_dir="${run_dir}/model"
demonstration_parents="${search_dir}/seeds/n17_q_policy_post703_attention_v2_v3_new_novel_best2_valid71_insertions.json"
source_model="${search_dir}/n17_q_policy_attention_v3/model/checkpoint_epoch28.pt"

mkdir -p "${run_dir}" "${model_dir}"
cd "${repo_dir}"

parent_count="$(
  "${python_bin}" - "${demonstration_parents}" <<'PY'
import json
import sys

print(len(json.load(open(sys.argv[1]))))
PY
)"
if [[ "${parent_count}" -lt 1 ]]; then
  echo "attention-v4 demonstration parent corpus is empty" >&2
  exit 2
fi
if [[ ! -s "${source_model}" ]]; then
  echo "attention-v3 source checkpoint is missing" >&2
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
    --seed 483268642
fi

if [[ ! -s "${model_dir}/checkpoint_epoch36.pt" ]]; then
  "${python_bin}" record_search/q_policy_search.py train \
    "${dataset}" \
    "${model_dir}" \
    --device cuda \
    --embed-dim 512 \
    --hidden-dims 512,512 \
    --state-features cardinality,inversion \
    --pooling attention \
    --epochs 36 \
    --save-every 2 \
    --batch-size 128 \
    --learning-rate 0.000004 \
    --policy-weight 1 \
    --validation-fraction 0.05 \
    --grad-clip 10 \
    --resume "${source_model}" \
    --seed 484268642
fi

echo "n17 attention-v4 validated policy training complete"
