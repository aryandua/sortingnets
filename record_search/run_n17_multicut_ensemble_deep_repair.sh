#!/bin/bash
set -euo pipefail

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
exact_results="${search_dir}/exact_results"
source_name=n17_q_policy_attention_v5_v4_ensemble_post1418_delta6786_multicut_feedback_replay_new_novel_best2.json
base_tag=n17_q_policy_attention_v5_v4_ensemble_post1418_delta6786_multicut_feedback_replay_new_novel_best2
primary=record_search/n17_q_policy_attention_v5/model/best_validation.pt
attention_v4=record_search/n17_q_policy_attention_v4/model/best_validation.pt
dqn=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/best_late_validation.pt
record_pattern='RECORD CANDIDATE FOUND|Q-POLICY RECORD CANDIDATE FOUND|TARGETED RADIUS2 RECORD|PIVOTED RADIUS2 RECORD|Q-GUIDED RADIUS[3456] RECORD'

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

cd "${repo_dir}"
for required in \
  "${search_dir}/candidates/${source_name}" \
  "${repo_dir}/${primary}" \
  "${repo_dir}/${attention_v4}" \
  "${repo_dir}/${dqn}"; do
  if [[ ! -s "${required}" ]]; then
    echo "required ensemble deep-repair input is missing: ${required}" >&2
    exit 3
  fi
done
if grep -R -q -E "${record_pattern}" \
    /var/log/portal/sortingnets_n17*.log 2>/dev/null; then
  echo "record marker present; multicut ensemble deep repair not started"
  exit 10
fi

radius5_templates="${base_tag}_q_guided_radius5_v5_v4_dqn_templates.json"
radius5_tag="${base_tag}_q_guided_radius5_v5_v4_dqn"
radius5_log="/var/log/portal/sortingnets_${radius5_tag}.log"
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius5_n17_a100.sh \
  "${source_name}" \
  "${radius5_templates}" \
  "${radius5_tag}" \
  "${primary}" \
  525268642 \
  "" \
  --ensemble-checkpoint "${repo_dir}/${attention_v4}" \
  --ensemble-checkpoint "${repo_dir}/${dqn}" \
  --ensemble-normalization zscore \
  --ensemble-disagreement-weight 0.15 \
  > "${radius5_log}" 2>&1
if grep -q -E "${record_pattern}" "${radius5_log}"; then
  echo "record marker present after multicut ensemble radius-five"
  exit 10
fi
summarize_q_queue \
  "${radius5_tag}" "${radius5_templates}" "${radius5_log}"

radius6_templates="${base_tag}_q_guided_radius6_v5_v4_dqn_templates.json"
radius6_tag="${base_tag}_q_guided_radius6_v5_v4_dqn"
radius6_log="/var/log/portal/sortingnets_${radius6_tag}.log"
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius6_n17_a100.sh \
  "${source_name}" \
  "${radius6_templates}" \
  "${radius6_tag}" \
  "${primary}" \
  526268642 \
  "" \
  --ensemble-checkpoint "${repo_dir}/${attention_v4}" \
  --ensemble-checkpoint "${repo_dir}/${dqn}" \
  --ensemble-normalization zscore \
  --ensemble-disagreement-weight 0.15 \
  > "${radius6_log}" 2>&1
if grep -q -E "${record_pattern}" "${radius6_log}"; then
  echo "record marker present after multicut ensemble radius-six"
  exit 10
fi
summarize_q_queue \
  "${radius6_tag}" "${radius6_templates}" "${radius6_log}"

record_search/run_n17_sat_remote.sh "${radius6_tag}" 8 10
