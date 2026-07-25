#!/bin/bash
set -euo pipefail

producer_pid="${1:-}"
if [[ -n "${producer_pid}" &&
      ! "${producer_pid}" =~ ^[1-9][0-9]*$ ]]; then
  echo "optional producer PID must be a positive integer" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
checkpoint=record_search/n17_q_policy_attention_v6/model/best_validation.pt
dataset=record_search/n17_q_policy_attention_v6/demonstrations_post_dqn_hybrid_expanded_permask12_suffix64_deduplicated.npz
known_basins=n17_rl_q_closed_loop_v6_hybrid_post1059_novel_best2.json
known_parents=n17_rl_q_closed_loop_v6_hybrid_post1059_verified71_parents.json
run_label=attention_v6_hybrid_feedback
run_dir="${search_dir}/n17_q_suffix_dqn_${run_label}"
log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v6_hybrid_feedback.log
record_pattern='RECORD CANDIDATE FOUND|Q-POLICY RECORD CANDIDATE FOUND|TARGETED RADIUS2 RECORD|PIVOTED RADIUS2 RECORD|Q-GUIDED RADIUS[3456] RECORD'

ready() {
  [[ -s "${repo_dir}/${checkpoint}" &&
     -s "${repo_dir}/${dataset}" &&
     -s "${search_dir}/candidates/${known_basins}" &&
     -s "${search_dir}/seeds/${known_parents}" ]]
}

while true; do
  if grep -R -q -E "${record_pattern}" \
      /var/log/portal/sortingnets_n17*.log 2>/dev/null; then
    echo "record marker present; attention-v6 DQN continuation not started"
    exit 10
  fi
  producer_running=0
  if [[ -n "${producer_pid}" ]] &&
      kill -0 "${producer_pid}" 2>/dev/null; then
    producer_running=1
  fi
  gpu_pipeline_complete=0
  if [[ -z "${producer_pid}" ||
        "${producer_running}" -eq 0 ||
        -e "${search_dir}/n17_attention_v6_gpu_pipeline_complete.marker" ]]; then
    gpu_pipeline_complete=1
  fi
  if ready &&
      [[ "${gpu_pipeline_complete}" -eq 1 ]]; then
    break
  fi
  if [[ -n "${producer_pid}" &&
        "${producer_running}" -eq 0 ]]; then
    echo "attention-v6 producer exited before continuation inputs were ready" >&2
    exit 3
  fi
  sleep 30
done

cd "${repo_dir}"
set +e
record_search/run_with_paused_learners.sh \
  bash record_search/run_q_suffix_dqn_checkpoint_feedback_n17_a100.sh \
  "${checkpoint}" \
  "${dataset}" \
  "${known_parents}" \
  "${run_label}" \
  12000 \
  523268642 \
  > "${log}" 2>&1
status=$?
set -e
if [[ "${status}" -eq 10 ]] ||
    grep -q -E "${record_pattern}" "${log}"; then
  echo "record marker present after attention-v6 DQN continuation"
  exit 10
fi
if [[ "${status}" -ne 0 ]]; then
  echo "attention-v6 DQN continuation failed with status ${status}" >&2
  exit "${status}"
fi
if [[ ! -s "${run_dir}/frontier.json" ]]; then
  echo "attention-v6 DQN continuation did not produce a frontier" >&2
  exit 3
fi

record_search/run_n17_feedback_harvest_repair.sh \
  "${run_dir}/frontier.json" \
  "${known_basins}" \
  "${known_parents}" \
  n17_q_suffix_dqn_attention_v6_hybrid_feedback_replay \
  n17_rl_q_closed_loop_v6_dqn_hybrid_post1059 \
  524268642 \
  524368642 \
  16 \
  4
