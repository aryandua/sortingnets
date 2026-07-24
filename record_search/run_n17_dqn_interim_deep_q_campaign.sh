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
  echo "record marker present; interim deep-Q campaign not started"
  exit 10
fi

cd "${repo_dir}"
interim_sources=()
for milestone in 2000 6000; do
  source="${search_dir}/candidates/n17_q_suffix_dqn_attention_v5_post1059_ep${milestone}_feedback_replay_new_novel_best2.json"
  if [[ -s "${source}" ]] &&
      [[ "$("${python_bin}" -c \
        'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
        "${source}")" -gt 0 ]]; then
    interim_sources+=("${source}")
  fi
done
if [[ "${#interim_sources[@]}" -eq 0 ]]; then
  echo "no interim DQN basins are available for deep Q repair"
  exit 0
fi

source_name=n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_novel_best2.json
source_path="${search_dir}/candidates/${source_name}"
"${python_bin}" record_search/merge_candidate_corpora.py \
  "${source_path}" \
  "${interim_sources[@]}" \
  --n 17 \
  --length 70 \
  --max-failures 2 \
  --workers 16 \
  --trusted-scalar-inputs \
  --compact-output

checkpoint=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/latest.pt
best_checkpoint=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/best_late_validation.pt
if [[ -s "${best_checkpoint}" ]]; then
  checkpoint="${best_checkpoint}"
fi
if [[ ! -s "${checkpoint}" ]]; then
  echo "final DQN checkpoint is missing" >&2
  exit 3
fi

radius5_templates=n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_novel_best2_q_guided_radius5_dqn_final_templates.json
radius5_tag=n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_novel_best2_q_guided_radius5_dqn_final
radius5_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_q_guided_radius5.log
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius5_n17_a100.sh \
  "${source_name}" \
  "${radius5_templates}" \
  "${radius5_tag}" \
  "${checkpoint}" \
  513268642 \
  > "${radius5_log}" 2>&1
if grep -q -E "${record_pattern}" "${radius5_log}"; then
  echo "record marker present after interim DQN radius-five search"
  exit 10
fi
summarize_q_queue "${radius5_tag}" "${radius5_templates}" "${radius5_log}"

radius6_templates=n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_novel_best2_q_guided_radius6_dqn_final_templates.json
radius6_tag=n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_novel_best2_q_guided_radius6_dqn_final
radius6_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_interim_feedback_q_guided_radius6.log
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius6_n17_a100.sh \
  "${source_name}" \
  "${radius6_templates}" \
  "${radius6_tag}" \
  "${checkpoint}" \
  514268642 \
  > "${radius6_log}" 2>&1
if grep -q -E "${record_pattern}" "${radius6_log}"; then
  echo "record marker present after interim DQN radius-six search"
  exit 10
fi
summarize_q_queue "${radius6_tag}" "${radius6_templates}" "${radius6_log}"

# SAT is CPU-bound and uses every comparator at the ten Q-selected positions.
record_search/run_n17_sat_remote.sh "${radius6_tag}" 8 5
