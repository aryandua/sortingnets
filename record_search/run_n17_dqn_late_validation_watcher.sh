#!/bin/bash
set -euo pipefail

dqn_pid="${1:?DQN PID is required}"
interval="${2:-500}"
if [[ ! "${dqn_pid}" =~ ^[1-9][0-9]*$ ||
      ! "${interval}" =~ ^[1-9][0-9]*$ ]]; then
  echo "DQN PID and episode interval must be positive integers" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
dqn_dir="${search_dir}/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents"
dqn_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_closed_loop.log
dataset="${search_dir}/n17_q_policy_attention_v5/demonstrations_post1059_feedback23682_suffix32_deduplicated.npz"
checkpoint="${dqn_dir}/latest.pt"
report="${dqn_dir}/latest_late_validation.json"
best_checkpoint="${dqn_dir}/best_late_validation.pt"
last_episode=-1

evaluate_latest() {
  "${python_bin}" "${search_dir}/evaluate_q_policy_checkpoint.py" \
    "${checkpoint}" \
    "${dataset}" \
    "${report}" \
    --minimum-position 64 \
    --batch-size 128 \
    --policy-weight 1 \
    --device cuda \
    --promote-to "${best_checkpoint}"
  last_episode="$(
    "${python_bin}" -c \
      'import json,sys; print(json.load(open(sys.argv[1]))["dqn_episode"])' \
      "${report}"
  )"
}

while kill -0 "${dqn_pid}" 2>/dev/null; do
  latest_logged="$(
    sed -n 's/^episode=\\([0-9][0-9]*\\) .*/\\1/p' "${dqn_log}" |
      tail -1
  )"
  if [[ -s "${checkpoint}" && -n "${latest_logged}" ]] &&
      (( last_episode < 0 || latest_logged - last_episode >= interval )); then
    evaluate_latest
  fi
  sleep 30
done

if [[ -s "${checkpoint}" ]]; then
  final_episode="$(
    "${python_bin}" - "${checkpoint}" <<'PY'
import sys
import torch

print(torch.load(sys.argv[1], map_location="cpu").get("dqn_episode", -1))
PY
  )"
  if (( final_episode > last_episode )); then
    evaluate_latest
  fi
fi

echo "late-horizon DQN validation watcher complete best=${best_checkpoint}"
