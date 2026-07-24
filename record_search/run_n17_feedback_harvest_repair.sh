#!/bin/bash
set -euo pipefail

frontier="${1:?merged Q-policy frontier path is required}"
known_basins="${2:?known size-70 basin corpus filename is required}"
known_parents="${3:?known size-71 parent corpus filename is required}"
run_tag="${4:?run tag is required}"
aggregate_tag="${5:?aggregate tag is required}"
pivot_seed="${6:?pivot seed is required}"
targeted_seed="${7:?targeted seed is required}"
workers="${8:-16}"
targeted_shards="${9:-4}"

for component in \
  "${known_basins}" "${known_parents}" "${run_tag}" "${aggregate_tag}"; do
  if [[ "${component}" == */* || "${component}" == "." ||
        "${component}" == ".." ]]; then
    echo "corpus names and tags must be plain filename components" >&2
    exit 2
  fi
done
if [[ ! "${workers}" =~ ^[1-9][0-9]*$ ||
      ! "${targeted_shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "worker and targeted-shard counts must be positive" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
known_basin_path="${search_dir}/candidates/${known_basins}"
known_parent_path="${search_dir}/seeds/${known_parents}"
novel_name="${run_tag}_new_novel_best2.json"
parent_delta_name="${run_tag}_new_novel_best2_valid71_insertions.json"
ranked_name="${run_tag}_new_novel_best2_internal_top16.json"
pivot_name="${run_tag}_new_novel_best2_radius2_pivots64_f32.json"
aggregate_basin_name="${aggregate_tag}_novel_best2.json"
aggregate_parent_name="${aggregate_tag}_verified71_parents.json"
novel="${search_dir}/candidates/${novel_name}"
parent_delta="${search_dir}/seeds/${parent_delta_name}"
ranked="${search_dir}/candidates/${ranked_name}"
pivots="${search_dir}/candidates/${pivot_name}"
aggregate_basins="${search_dir}/candidates/${aggregate_basin_name}"
aggregate_parents="${search_dir}/seeds/${aggregate_parent_name}"

case "${frontier}" in
  /*) frontier_path="${frontier}" ;;
  *) frontier_path="${repo_dir}/${frontier}" ;;
esac
frontier_path="$(realpath -e "${frontier_path}")"
case "${frontier_path}" in
  "${search_dir}"/*) ;;
  *)
    echo "frontier must resolve below ${search_dir}" >&2
    exit 2
    ;;
esac
for required in \
  "${frontier_path}" "${known_basin_path}" "${known_parent_path}"; do
  if [[ ! -s "${required}" ]]; then
    echo "required corpus is missing or empty: ${required}" >&2
    exit 2
  fi
done

cd "${repo_dir}"

record_search/harvest_n17_frontier.sh \
  "${frontier_path}" \
  "${known_basin_path}" \
  "${novel}" \
  "${parent_delta}" \
  "${workers}"

novel_count="$(
  "${python_bin}" - "${novel}" <<'PY'
import json
import sys

print(len(json.load(open(sys.argv[1]))))
PY
)"
if [[ "${novel_count}" -eq 0 ]]; then
  echo "feedback frontier contains no novel two-failure basins"
  exit 0
fi

"${python_bin}" record_search/merge_candidate_corpora.py \
  "${aggregate_basins}" \
  "${known_basin_path}" \
  "${novel}" \
  --n 17 \
  --length 70 \
  --max-failures 2 \
  --workers "${workers}" \
  --trusted-scalar-inputs \
  --compact-output

"${python_bin}" record_search/merge_seed_corpora.py \
  "${aggregate_parents}" \
  "${known_parent_path}" \
  "${parent_delta}" \
  --n 17 \
  --length 71 \
  --workers "${workers}" \
  --trusted-verified-inputs

"${python_bin}" record_search/rank_repair_positions.py \
  "${novel}" \
  "${ranked}" \
  --n 17 \
  --length 70 \
  --top 16 \
  --objective failures \
  --workers "${workers}" \
  --actions-per-position 16

"${python_bin}" record_search/build_radius2_pivots.py \
  "${ranked}" \
  "${pivots}" \
  --n 17 \
  --length 70 \
  --max-failures 32 \
  --max-per-mask 2 \
  --max-per-source 64 \
  --workers "${workers}" \
  --scalar-sources

record_search/run_n17_exact_repair_wave.sh \
  "${pivot_name}" \
  "${ranked_name}" \
  "${run_tag}_new_novel_best2" \
  "${pivot_seed}" \
  "${targeted_seed}" \
  "${targeted_shards}"

exact_tag="${run_tag}_new_novel_best2"
exact_results="${search_dir}/exact_results"
pivot_run="${search_dir}/${exact_tag}_radius2_pivots64_f32"
targeted_run="${search_dir}/${exact_tag}_targeted_radius2_top16"
mkdir -p "${exact_results}"

set +e
pivot_verification="$(
  "${python_bin}" record_search/verifier.py \
    "${pivot_run}/best_candidate.json" \
    --n 17 \
    --expect-length 70 \
    --scalar 2>&1
)"
pivot_status=$?
set -e
printf "%s\n" "${pivot_verification}"
if [[ "${pivot_status}" -ne 1 ]]; then
  echo "completed pivot winner did not independently verify as invalid" >&2
  exit 3
fi
cp "${pivot_run}/best_candidate.json" \
  "${exact_results}/${exact_tag}_radius2_pivots64_f32_scalar_verified_best.json"

"${python_bin}" record_search/summarize_exact_queue.py \
  "${targeted_run}" \
  "${ranked}" \
  "${exact_results}/${exact_tag}_targeted_radius2_top16_summary.json" \
  "${exact_results}/${exact_tag}_targeted_radius2_top16_scalar_verified_bests.json" \
  --n 17 \
  --length 70 \
  --workers "${workers}"

cp "/var/log/portal/sortingnets_${exact_tag}_radius2_pivots64_f32.log" \
  "${exact_results}/sortingnets_${exact_tag}_radius2_pivots64_f32.log"
cp "/var/log/portal/sortingnets_${exact_tag}_targeted_radius2_top16.log" \
  "${exact_results}/sortingnets_${exact_tag}_targeted_radius2_top16.log"

"${python_bin}" - \
  "${aggregate_basins}" "${aggregate_parents}" <<'PY'
import json
import sys

print(
    "aggregate_basins={} aggregate_parents={}".format(
        len(json.load(open(sys.argv[1]))),
        len(json.load(open(sys.argv[2]))),
    )
)
PY
