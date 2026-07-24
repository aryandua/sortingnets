#!/bin/bash
set -euo pipefail

wait_pid="${1:-}"
if [[ -n "${wait_pid}" && ! "${wait_pid}" =~ ^[1-9][0-9]*$ ]]; then
  echo "optional wait PID must be a positive integer" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
record_pattern='RECORD CANDIDATE FOUND|Q-POLICY RECORD CANDIDATE FOUND|TARGETED RADIUS2 RECORD|PIVOTED RADIUS2 RECORD|Q-GUIDED RADIUS[3456] RECORD'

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

python_bin="${repo_dir}/.venv-rl/bin/python"
exact_results="${search_dir}/exact_results"
mkdir -p "${exact_results}"
"${python_bin}" record_search/summarize_exact_queue.py \
  "${search_dir}/${radius6_tag}" \
  "${search_dir}/candidates/${radius6_templates}" \
  "${exact_results}/${radius6_tag}_summary.json" \
  "${exact_results}/${radius6_tag}_scalar_verified_bests.json" \
  --n 17 \
  --length 70 \
  --workers 16
cp "${radius6_log}" \
  "${exact_results}/sortingnets_${radius6_tag}.log"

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
