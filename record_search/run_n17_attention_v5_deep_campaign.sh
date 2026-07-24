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
  while kill -0 "${wait_pid}" 2>/dev/null &&
      ps -eo args= |
        grep -F "q_policy_search.py sample" |
        grep -F "n17_q_policy_attention_v5_v4_ensemble_post1059" \
          > /dev/null; do
    sleep 30
  done
fi

if grep -R -q -E "${record_pattern}" \
    /var/log/portal/sortingnets_n17*.log 2>/dev/null; then
  echo "record marker present; attention-v5 deep campaign not started"
  exit 10
fi

cd "${repo_dir}"

radius6_source=n17_q_policy_attention_v5_post1059_feedback_replay_new_novel_best2.json
radius6_templates=n17_q_policy_attention_v5_post1059_feedback_replay_new_novel_best2_q_guided_radius6_v5_e43_templates.json
radius6_tag=n17_q_policy_attention_v5_post1059_feedback_replay_new_novel_best2_q_guided_radius6_v5_e43
radius6_log=/var/log/portal/sortingnets_n17_q_policy_attention_v5_post1059_feedback_q_guided_radius6.log

record_search/run_with_paused_learners.sh \
  bash record_search/run_q_guided_radius6_n17_a100.sh \
  "${radius6_source}" \
  "${radius6_templates}" \
  "${radius6_tag}" \
  record_search/n17_q_policy_attention_v5/model/best_validation.pt \
  506268642 \
  58 \
  > "${radius6_log}" 2>&1

if grep -q -E "${record_pattern}" "${radius6_log}"; then
  echo "record marker present after radius-six search; DQN not started"
  exit 10
fi

summarize_q_queue "${radius6_tag}" "${radius6_templates}" "${radius6_log}"

dqn_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_closed_loop.log
(
  record_search/run_q_suffix_dqn_attention_v5_feedback_n17_a100.sh \
    n17_q_policy_post1059_feedback_delta23682_verified71_parents.json \
    post1059_feedback_delta23682_parents \
    12000

  known_basins=n17_rl_q_closed_loop_v5_post1059_novel_best2.json
  known_parents=n17_rl_q_closed_loop_v5_post1059_verified71_parents.json
  if [[ -s "${search_dir}/candidates/n17_rl_q_closed_loop_v5_v4_ensemble_post1059_novel_best2.json" &&
        -s "${search_dir}/seeds/n17_rl_q_closed_loop_v5_v4_ensemble_post1059_verified71_parents.json" ]]; then
    known_basins=n17_rl_q_closed_loop_v5_v4_ensemble_post1059_novel_best2.json
    known_parents=n17_rl_q_closed_loop_v5_v4_ensemble_post1059_verified71_parents.json
  fi

  frontier="${search_dir}/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/frontier.json"
  record_search/run_n17_feedback_harvest_repair.sh \
    "${frontier}" \
    "${known_basins}" \
    "${known_parents}" \
    n17_q_suffix_dqn_attention_v5_post1059_feedback_replay \
    n17_rl_q_closed_loop_v5_v4_ensemble_dqn_post1059 \
    504268642 \
    504368642 \
    16 \
    4
) > "${dqn_log}" 2>&1

dqn_source=n17_q_suffix_dqn_attention_v5_post1059_feedback_replay_new_novel_best2.json
dqn_source_path="${search_dir}/candidates/${dqn_source}"
if [[ -s "${dqn_source_path}" ]] &&
    [[ "$("${python_bin}" -c \
      'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
      "${dqn_source_path}")" -gt 0 ]]; then
  dqn_checkpoint=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/latest.pt
  dqn_best=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/best_late_validation.pt
  if [[ -s "${dqn_best}" ]]; then
    dqn_checkpoint="${dqn_best}"
  fi

  dqn_radius5_templates=n17_q_suffix_dqn_attention_v5_post1059_feedback_replay_new_novel_best2_q_guided_radius5_dqn_latest_templates.json
  dqn_radius5_tag=n17_q_suffix_dqn_attention_v5_post1059_feedback_replay_new_novel_best2_q_guided_radius5_dqn_latest
  dqn_radius5_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_feedback_q_guided_radius5.log
  record_search/run_with_paused_learners.sh \
    bash record_search/run_q_guided_radius5_n17_a100.sh \
    "${dqn_source}" \
    "${dqn_radius5_templates}" \
    "${dqn_radius5_tag}" \
    "${dqn_checkpoint}" \
    507268642 \
    > "${dqn_radius5_log}" 2>&1
  if grep -q -E "${record_pattern}" "${dqn_radius5_log}"; then
    echo "record marker present after DQN radius-five search"
    exit 10
  fi
  summarize_q_queue \
    "${dqn_radius5_tag}" "${dqn_radius5_templates}" "${dqn_radius5_log}"

  dqn_radius6_templates=n17_q_suffix_dqn_attention_v5_post1059_feedback_replay_new_novel_best2_q_guided_radius6_dqn_latest_templates.json
  dqn_radius6_tag=n17_q_suffix_dqn_attention_v5_post1059_feedback_replay_new_novel_best2_q_guided_radius6_dqn_latest
  dqn_radius6_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_feedback_q_guided_radius6.log
  record_search/run_with_paused_learners.sh \
    bash record_search/run_q_guided_radius6_n17_a100.sh \
    "${dqn_source}" \
    "${dqn_radius6_templates}" \
    "${dqn_radius6_tag}" \
    "${dqn_checkpoint}" \
    508268642 \
    > "${dqn_radius6_log}" 2>&1
  if grep -q -E "${record_pattern}" "${dqn_radius6_log}"; then
    echo "record marker present after DQN radius-six search"
    exit 10
  fi
  summarize_q_queue \
    "${dqn_radius6_tag}" "${dqn_radius6_templates}" "${dqn_radius6_log}"
fi
