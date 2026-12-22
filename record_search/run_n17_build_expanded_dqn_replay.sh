#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir=record_search/n17_q_policy_attention_v6
parents=record_search/seeds/n17_q_policy_attention_v6_multicut_permask12_new_novel_best2_valid71_insertions.json
base="${run_dir}/demonstrations_post_dqn_hybrid_suffix32_deduplicated.npz"
incremental="${run_dir}/demonstrations_expanded_permask12_suffix64_deduplicated.npz"
output="${run_dir}/demonstrations_post_dqn_hybrid_expanded_permask12_suffix64_deduplicated.npz"

cd "${repo_dir}"
for required in "${parents}" "${base}"; do
  if [[ ! -s "${required}" ]]; then
    echo "expanded DQN replay input is missing: ${required}" >&2
    exit 3
  fi
done

if [[ ! -s "${incremental}" ]]; then
  "${python_bin}" record_search/q_policy_search.py build-demonstrations \
    "${incremental}" \
    "${parents}" \
    --n 17 \
    --parent-length 71 \
    --commuted-variants 0 \
    --workers 16 \
    --trajectory-batch-size 64 \
    --minimum-position 64 \
    --deduplicate-states \
    --trusted-parents \
    --seed 523168642
fi

if [[ ! -s "${output}" ]]; then
  "${python_bin}" record_search/merge_q_policy_datasets.py \
    "${output}" \
    "${base}" \
    "${incremental}"
fi

sha256sum "${parents}" "${base}" "${incremental}" "${output}"
"${python_bin}" - "${incremental}" "${output}" <<'PY'
import numpy as np
import sys

for path in sys.argv[1:]:
    with np.load(path) as data:
        print(
            "{} transitions={} tokens={} minimum_position={}".format(
                path,
                len(data["actions"]),
                len(data["states"]),
                int(data["minimum_position"][0]),
            )
        )
PY
