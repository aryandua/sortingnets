#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

target="${1:?target must be n13, n13p, n13h, n14, n14p, n14m, n14h, n14e, n14r3, n15, n15p, n15s, n15m, or n16}"
island="${2:?island id is required}"
search_dir=/workspace/sortingnets-record-search/record_search

case "${target}" in
  n13)
    binary=./gpu_search_n13
    seeds="${search_dir}/seeds/n13_45.json"
    numeric_target=13
    ;;
  n13p)
    binary=./gpu_search_n13
    seeds="${search_dir}/seeds/n13_projected_45.json"
    numeric_target=131
    ;;
  n13h)
    binary=./gpu_search_n13
    seeds="${search_dir}/seeds/n13_hybrid_projected_45.json"
    numeric_target=132
    ;;
  n14)
    binary=./gpu_search
    seeds=/workspace/sortingnets-record-search/eval_results/n14_ep70000_fixed2/unique_networks_len51.json
    numeric_target=14
    ;;
  n14p)
    binary=./gpu_search
    seeds="${search_dir}/seeds/n14_from_n15_51.json"
    numeric_target=142
    ;;
  n14m)
    binary=./gpu_search
    seeds="${search_dir}/seeds/n14_multilevel_51.json"
    numeric_target=143
    ;;
  n14h)
    binary=./gpu_search
    seeds="${search_dir}/seeds/n14_hybrid_51.json"
    numeric_target=141
    ;;
  n14r3)
    binary=./gpu_search
    seeds="${search_dir}/seeds/n14_basin01_parent_51.json"
    numeric_target=144
    ;;
  n14e)
    binary=./gpu_search
    seeds="${search_dir}/generated_seeds/n14_equivalent_51.json"
    numeric_target=145
    ;;
  n15)
    binary=./gpu_search_n15
    seeds="${search_dir}/seeds/n15_56.json"
    numeric_target=15
    ;;
  n15p)
    binary=./gpu_search_n15
    seeds="${search_dir}/seeds/n15_projected_56.json"
    numeric_target=151
    ;;
  n15s)
    binary=./gpu_search_n15
    seeds="${search_dir}/seeds/n15_snapshot_56.json"
    numeric_target=152
    ;;
  n15m)
    binary=./gpu_search_n15
    seeds="${search_dir}/seeds/n15_multilevel_56.json"
    numeric_target=153
    ;;
  n16)
    binary=./gpu_search_n16
    seeds="${search_dir}/seeds/n16_60.json"
    numeric_target=16
    ;;
  *)
    echo "unsupported target: ${target}" >&2
    exit 2
    ;;
esac

run_dir="${search_dir}/${target}_island_${island}"
checkpoint="${run_dir}/checkpoint.txt"
random_seed=$((numeric_target * 1000000 + island * 7919 + 20260723))

cd "${search_dir}"
mkdir -p "${run_dir}"

common_args=(
  --output "${run_dir}"
  --population 8192
  --batch 131072
  --generations 0
  --checkpoint-every 25
)

if [[ "${island}" -eq 2 ]]; then
  # Island one already exhausts every one-comparator replacement from the
  # shared seed corpus. Avoid duplicating that expensive deterministic pass;
  # island two specializes immediately in the inversion-event objective.
  common_args+=(--objective inversions --skip-radius1)
fi

if [[ "${target}" == n14r3 ]]; then
  common_args+=(
    --intensify-centers 1
    --radius3-centers 1
    --radius3-positions 0,8,9,14,21,26,31,32,36,40
  )
fi

if [[ "${target}" == n14e ]]; then
  common_args+=(--skip-radius1)
fi

if [[ -s "${checkpoint}" ]]; then
  exec stdbuf -oL -eL "${binary}" \
    --resume "${checkpoint}" \
    "${common_args[@]}"
else
  exec stdbuf -oL -eL "${binary}" \
    --seeds "${seeds}" \
    --seed "${random_seed}" \
    "${common_args[@]}"
fi
