#!/bin/bash
set -euo pipefail

milestone="${1:?episode milestone is required}"
dqn_pid="${2:?DQN PID is required}"
if [[ ! "${milestone}" =~ ^[1-9][0-9]*$ ||
      ! "${dqn_pid}" =~ ^[1-9][0-9]*$ ]]; then
  echo "milestone must be a positive multiple of 100 and PID positive" >&2
  exit 2
fi
if (( milestone % 100 != 0 )); then
  echo "milestone must be a positive multiple of 100" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
dqn_dir="${search_dir}/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents"
dqn_log=/var/log/portal/sortingnets_n17_q_suffix_dqn_attention_v5_post1059_closed_loop.log
frontier="${dqn_dir}/frontier.json"
snapshot="${dqn_dir}/frontier_ep${milestone}_best2.json"
run_tag="n17_q_suffix_dqn_attention_v5_post1059_ep${milestone}_feedback_replay"
record_pattern='RECORD CANDIDATE FOUND|Q-POLICY RECORD CANDIDATE FOUND|TARGETED RADIUS2 RECORD|PIVOTED RADIUS2 RECORD|Q-GUIDED RADIUS[3456] RECORD'

while kill -0 "${dqn_pid}" 2>/dev/null &&
    ! grep -q -E "^episode=${milestone} " "${dqn_log}" 2>/dev/null; do
  if grep -R -q -E "${record_pattern}" \
      /var/log/portal/sortingnets_n17*.log 2>/dev/null; then
    echo "record marker present; DQN feedback checkpoint cancelled"
    exit 10
  fi
  sleep 30
done
if ! grep -q -E "^episode=${milestone} " "${dqn_log}" 2>/dev/null; then
  echo "DQN ended before episode ${milestone}" >&2
  exit 3
fi

# The progress line is emitted immediately before the atomic frontier save.
sleep 5
if [[ ! -s "${frontier}" ]]; then
  echo "DQN frontier is missing at episode ${milestone}" >&2
  exit 3
fi

"${python_bin}" - "${frontier}" "${snapshot}" <<'PY'
import json
import sys
from pathlib import Path

source, output = map(Path, sys.argv[1:])
frontier = json.loads(source.read_text())
selected = [
    item
    for item in frontier
    if int(item["failing_input_count"]) == 2
]
temporary = output.with_name(output.name + ".tmp")
temporary.write_text(json.dumps(selected, separators=(",", ":")) + "\n")
temporary.replace(output)
print(
    f"frontier={len(frontier)} two_failure={len(selected)} "
    f"snapshot={output}",
    flush=True,
)
PY

if [[ "$("${python_bin}" -c \
  'import json,sys; print(len(json.load(open(sys.argv[1]))))' \
  "${snapshot}")" -eq 0 ]]; then
  echo "episode ${milestone} has no two-failure frontier entries"
  exit 0
fi

cd "${repo_dir}"
record_search/run_n17_feedback_harvest_repair.sh \
  "${snapshot}" \
  n17_rl_q_closed_loop_v5_v4_ensemble_post1059_novel_best2.json \
  n17_rl_q_closed_loop_v5_v4_ensemble_post1059_verified71_parents.json \
  "${run_tag}" \
  n17_rl_q_closed_loop_v5_v4_ensemble_post1059 \
  "$((512268642 + milestone))" \
  "$((512368642 + milestone))" \
  16 \
  4
