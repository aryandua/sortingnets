#!/bin/bash
set -euo pipefail

wait_pid="${1:-}"
if [[ -n "${wait_pid}" && ! "${wait_pid}" =~ ^[1-9][0-9]*$ ]]; then
  echo "optional wait PID must be a positive integer" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
exact_results="${search_dir}/exact_results"
record_pattern='RECORD CANDIDATE FOUND|Q-POLICY RECORD CANDIDATE FOUND|TARGETED RADIUS2 RECORD|PIVOTED RADIUS2 RECORD|Q-GUIDED RADIUS[3456] RECORD'
parent_corpus=n17_attention_v6_feedback_valid71_parents.json
run_name=n17_q_policy_attention_v6_hybrid_feedback_multicut
run_dir="${search_dir}/${run_name}"
checkpoint=record_search/n17_q_policy_attention_v6/model/best_validation.pt
demonstrations=record_search/n17_q_policy_attention_v6/demonstrations_post_dqn_hybrid_suffix32_deduplicated.npz
attention_v5=record_search/n17_q_policy_attention_v5/model/best_validation.pt
attention_v4=record_search/n17_q_policy_attention_v4/model/best_validation.pt
late_dqn=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/best_late_validation.pt
cuts=(67 65 64)
shard_counts=(16 32 32)
disagreement_weights=(0.10 0.25 0.40)
potential_weights=(0.00 0.15 0.30)

summarize_q_queue() {
  local run_tag="${1:?run tag is required}"
  local templates="${2:?template corpus is required}"
  local run_log="${3:?run log is required}"
  mkdir -p "${exact_results}"
  "${python_bin}" record_search/summarize_exact_queue.py \
    "${search_dir}/${run_tag}" \
    "${search_dir}/candidates/${templates}" \
    "${exact_results}/${run_tag}_summary.json" \
    "${exact_results}/${run_tag}_scalar_verified_bests.json" \
    --n 17 \
    --length 70 \
    --workers 16
  cp "${run_log}" "${exact_results}/sortingnets_${run_tag}.log"
}

if [[ -n "${wait_pid}" ]]; then
  while kill -0 "${wait_pid}" 2>/dev/null; do
    sleep 30
  done
fi
if grep -R -q -E "${record_pattern}" \
    /var/log/portal/sortingnets_n17*.log 2>/dev/null; then
  echo "record marker present; attention-v6 campaign not started"
  exit 10
fi

cd "${repo_dir}"
rm -f "${search_dir}/n17_attention_v6_gpu_pipeline_complete.marker"
parent_sources=(
  "${search_dir}/seeds/n17_attention_v5_v4_dqn_hybrid_feedback_valid71_parents.json"
)
for source in \
    "${search_dir}/seeds/n17_q_policy_attention_v5_v4_ensemble_post1418_delta6786_multicut_feedback_replay_new_novel_best2_valid71_insertions.json" \
    "${search_dir}/seeds/n17_q_policy_attention_v5_v4_dqn_ensemble_hybrid_multicut_feedback_replay_new_novel_best2_valid71_insertions.json"; do
  if [[ -s "${source}" ]]; then
    parent_sources+=("${source}")
  fi
done
"${python_bin}" record_search/merge_seed_corpora.py \
  "${search_dir}/seeds/${parent_corpus}" \
  "${parent_sources[@]}" \
  --n 17 \
  --length 71 \
  --workers 16 \
  --trusted-verified-inputs

training_log=/var/log/portal/sortingnets_n17_q_policy_attention_v6_training.log
if [[ ! -s "${checkpoint}" || ! -s "${demonstrations}" ]]; then
  record_search/run_with_paused_learners.sh \
    bash record_search/run_q_policy_attention_v6_n17_a100.sh \
    "${parent_corpus}" \
    > "${training_log}" 2>&1
else
  echo "reusing completed attention-v6 checkpoint and demonstrations"
fi
if [[ ! -s "${checkpoint}" || ! -s "${attention_v5}" ||
      ! -s "${attention_v4}" || ! -s "${late_dqn}" ||
      ! -s "${demonstrations}" ]]; then
  echo "attention-v6 ensemble checkpoint is missing" >&2
  exit 3
fi

for index in "${!cuts[@]}"; do
  cut="${cuts[index]}"
  shards="${shard_counts[index]}"
  disagreement_weight="${disagreement_weights[index]}"
  potential_weight="${potential_weights[index]}"
  log="/var/log/portal/sortingnets_${run_name}_cut${cut}.log"
  set +e
  record_search/run_with_paused_learners.sh \
    bash record_search/run_q_policy_checkpoint_feedback_n17_a100.sh \
    "${checkpoint}" \
    "${parent_corpus}" \
    "${run_name}" \
    "${shards}" \
    "${cut}" \
    "$((519268710 + cut))" \
    --ensemble-checkpoint "${attention_v5}" \
    --ensemble-checkpoint "${attention_v4}" \
    --ensemble-checkpoint "${late_dqn}" \
    --ensemble-normalization zscore \
    --ensemble-disagreement-weight "${disagreement_weight}" \
    --beam-width 128 \
    --beam-actions 12 \
    --beam-actions-per-policy 2 \
    --beam-score-mode cumulative-advantage \
    --beam-potential-weight "${potential_weight}" \
    > "${log}" 2>&1
  status=$?
  set -e
  if [[ "${status}" -eq 10 ]] ||
      grep -q -E "${record_pattern}" "${log}"; then
    echo "record marker present after attention-v6 cut ${cut}"
    exit 10
  fi
  if [[ "${status}" -ne 0 ]]; then
    echo "attention-v6 cut ${cut} failed with status ${status}" >&2
    exit "${status}"
  fi
done

success_files=()
near_files=()
frontier_files=()
for index in "${!cuts[@]}"; do
  cut="${cuts[index]}"
  shards="${shard_counts[index]}"
  suffix="deleted_cut${cut}_sharded${shards}.json"
  success_files+=("${run_dir}/samples/${suffix}")
  near_files+=("${run_dir}/near/${suffix}")
  frontier_files+=("${run_dir}/frontier/${suffix}")
done
merged_success="${run_dir}/samples/deleted_multicut64_65_67.json"
merged_near="${run_dir}/near/deleted_multicut64_65_67.json"
merged_frontier="${run_dir}/frontier/deleted_multicut64_65_67.json"
"${python_bin}" record_search/merge_q_policy_shards.py \
  "${merged_success}" \
  "${merged_near}" \
  "${merged_frontier}" \
  --success-files "${success_files[@]}" \
  --near-files "${near_files[@]}" \
  --frontier-files "${frontier_files[@]}" \
  --frontier-limit 32768

if "${python_bin}" - "${merged_success}" <<'PY'
import json
import sys

raise SystemExit(0 if json.load(open(sys.argv[1])) else 1)
PY
then
  "${python_bin}" record_search/verifier.py \
    "${merged_success}" --n 17 --expect-length 70 --scalar
  echo "Q-POLICY RECORD CANDIDATE FOUND ${run_name} merged"
  exit 10
fi

known_basins=n17_rl_q_closed_loop_v5_v4_ensemble_dqn_post1059_novel_best2.json
known_parents=n17_rl_q_closed_loop_v5_v4_ensemble_dqn_post1059_verified71_parents.json
for prefix in \
    n17_rl_q_closed_loop_v5_v4_dqn_hybrid_multicut_post1059 \
    n17_rl_q_closed_loop_v5_v4_ensemble_dqn_multicut_post1059; do
  if [[ -s "${search_dir}/candidates/${prefix}_novel_best2.json" &&
        -s "${search_dir}/seeds/${prefix}_verified71_parents.json" ]]; then
    known_basins="${prefix}_novel_best2.json"
    known_parents="${prefix}_verified71_parents.json"
    break
  fi
done

feedback_tag=n17_q_policy_attention_v6_hybrid_multicut_feedback_replay
aggregate_prefix=n17_rl_q_closed_loop_v6_hybrid_post1059
record_search/run_n17_feedback_harvest_repair.sh \
  "${merged_frontier}" \
  "${known_basins}" \
  "${known_parents}" \
  "${feedback_tag}" \
  "${aggregate_prefix}" \
  520268642 \
  520368642 \
  16 \
  4

source_name="${feedback_tag}_new_novel_best2.json"
source_path="${search_dir}/candidates/${source_name}"
if [[ ! -s "${source_path}" ]] ||
    [[ "$("${python_bin}" -c \
      'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
      "${source_path}")" -eq 0 ]]; then
  echo "attention-v6 produced no novel basins for deep repair"
  exit 0
fi

radius5_templates="${feedback_tag}_new_novel_best2_q_guided_radius5_v6_templates.json"
radius5_tag="${feedback_tag}_new_novel_best2_q_guided_radius5_v6"
radius5_log=/var/log/portal/sortingnets_n17_q_policy_attention_v6_feedback_q_guided_radius5.log
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius5_n17_a100.sh \
  "${source_name}" \
  "${radius5_templates}" \
  "${radius5_tag}" \
  "${checkpoint}" \
  521268642 \
  > "${radius5_log}" 2>&1
if grep -q -E "${record_pattern}" "${radius5_log}"; then
  echo "record marker present after attention-v6 radius-five"
  exit 10
fi
summarize_q_queue "${radius5_tag}" "${radius5_templates}" "${radius5_log}"

radius6_templates="${feedback_tag}_new_novel_best2_q_guided_radius6_v6_templates.json"
radius6_tag="${feedback_tag}_new_novel_best2_q_guided_radius6_v6"
radius6_log=/var/log/portal/sortingnets_n17_q_policy_attention_v6_feedback_q_guided_radius6.log
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius6_n17_a100.sh \
  "${source_name}" \
  "${radius6_templates}" \
  "${radius6_tag}" \
  "${checkpoint}" \
  522268642 \
  > "${radius6_log}" 2>&1
if grep -q -E "${record_pattern}" "${radius6_log}"; then
  echo "record marker present after attention-v6 radius-six"
  exit 10
fi
summarize_q_queue "${radius6_tag}" "${radius6_templates}" "${radius6_log}"

touch "${search_dir}/n17_attention_v6_gpu_pipeline_complete.marker"
record_search/run_n17_sat_remote.sh "${radius6_tag}" 8 5
