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
record_pattern='RECORD CANDIDATE FOUND|Q-POLICY RECORD CANDIDATE FOUND|TARGETED RADIUS2 RECORD|PIVOTED RADIUS2 RECORD|Q-GUIDED RADIUS[3456] RECORD'
parent_corpus=n17_attention_v5_v4_dqn_hybrid_feedback_valid71_parents.json
run_suffix=hybrid_feedback_multicut
run_name="n17_q_policy_attention_v5_v4_dqn_ensemble_${run_suffix}"
run_dir="${search_dir}/${run_name}"
cuts=(67 66 65 64)
disagreement_weights=(0 0.15 0.30 0.50)
shards=8

if [[ -n "${wait_pid}" ]]; then
  while kill -0 "${wait_pid}" 2>/dev/null; do
    sleep 30
  done
fi

if grep -R -q -E "${record_pattern}" \
    /var/log/portal/sortingnets_n17*.log 2>/dev/null; then
  echo "record marker present; attention/DQN ensemble campaign not started"
  exit 10
fi

cd "${repo_dir}"
parent_sources=(
  "${search_dir}/seeds/n17_q_policy_attention_v5_v4_ensemble_post1059_feedback_replay_new_novel_best2_valid71_insertions.json"
)
for source in \
    "${search_dir}/seeds/n17_q_suffix_dqn_attention_v5_post1059_ep2000_feedback_replay_new_novel_best2_valid71_insertions.json" \
    "${search_dir}/seeds/n17_q_suffix_dqn_attention_v5_post1059_ep6000_feedback_replay_new_novel_best2_valid71_insertions.json" \
    "${search_dir}/seeds/n17_q_suffix_dqn_attention_v5_post1059_feedback_replay_new_novel_best2_valid71_insertions.json"; do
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

for index in "${!cuts[@]}"; do
  cut="${cuts[index]}"
  disagreement_weight="${disagreement_weights[index]}"
  log="/var/log/portal/sortingnets_${run_name}_cut${cut}.log"
  set +e
  record_search/run_with_paused_learners.sh \
    bash record_search/run_q_policy_attention_v5_v4_dqn_ensemble_feedback_n17_a100.sh \
    "${parent_corpus}" \
    "${run_suffix}" \
    "${shards}" \
    "${cut}" \
    "${disagreement_weight}" \
    > "${log}" 2>&1
  status=$?
  set -e
  if [[ "${status}" -eq 10 ]] ||
      grep -q -E "${record_pattern}" "${log}"; then
    echo "record marker present after attention/DQN cut ${cut}"
    exit 10
  fi
  if [[ "${status}" -ne 0 ]]; then
    echo "attention/DQN cut ${cut} failed with status ${status}" >&2
    exit "${status}"
  fi
done

success_files=()
near_files=()
frontier_files=()
for cut in "${cuts[@]}"; do
  suffix="deleted_cut${cut}_sharded${shards}.json"
  success_files+=("${run_dir}/samples/${suffix}")
  near_files+=("${run_dir}/near/${suffix}")
  frontier_files+=("${run_dir}/frontier/${suffix}")
done

merged_success="${run_dir}/samples/deleted_multicut64_67.json"
merged_near="${run_dir}/near/deleted_multicut64_67.json"
merged_frontier="${run_dir}/frontier/deleted_multicut64_67.json"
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

known_basins=n17_rl_q_closed_loop_v5_v4_ensemble_post1059_novel_best2.json
known_parents=n17_rl_q_closed_loop_v5_v4_ensemble_post1059_verified71_parents.json
for prefix in \
    n17_rl_q_closed_loop_v5_v4_ensemble_dqn_multicut_post1059 \
    n17_rl_q_closed_loop_v5_v4_ensemble_dqn_post1059; do
  if [[ -s "${search_dir}/candidates/${prefix}_novel_best2.json" &&
        -s "${search_dir}/seeds/${prefix}_verified71_parents.json" ]]; then
    known_basins="${prefix}_novel_best2.json"
    known_parents="${prefix}_verified71_parents.json"
    break
  fi
done

record_search/run_n17_feedback_harvest_repair.sh \
  "${merged_frontier}" \
  "${known_basins}" \
  "${known_parents}" \
  n17_q_policy_attention_v5_v4_dqn_ensemble_hybrid_multicut_feedback_replay \
  n17_rl_q_closed_loop_v5_v4_dqn_hybrid_multicut_post1059 \
  516268642 \
  516368642 \
  16 \
  4
