#!/bin/bash
set -uo pipefail

repo_dir="${SORTINGNETS_REPO:-/home/aryan/sortingnets}"
research_dir="${SORTINGNETS_RESEARCH:-/home/aryan/research/sortingnets}"
python_bin="${SAT_PYTHON:-${research_dir}/.venv-sat/bin/python}"
corpus="${repo_dir}/record_search/candidates/n15_q_extension55_templates.json"
result_dir="${research_dir}/candidates/n15_q_extension55"
report_dir="${research_dir}/sat_reports/n15_q_extension55"
log_dir="${research_dir}/logs/n15_q_extension55"
mkdir -p "${result_dir}" "${report_dir}" "${log_dir}"
cd "${repo_dir}"

jobs=(
  "00|0,18,36,54"
  "01|0,24,40,54"
  "02|6,20,34,48"
  "07|0,18,36,54"
  "08|0,24,40,54"
  "09|6,20,34,48"
  "14|0,18,36,54"
  "21|0,18,36,54"
)

children=()
stop_children() {
  if [[ "${#children[@]}" -gt 0 ]]; then
    kill -TERM "${children[@]}" 2>/dev/null || true
  fi
}
trap stop_children TERM INT

for entry in "${jobs[@]}"; do
  index="${entry%%|*}"
  positions="${entry#*|}"
  output="${result_dir}/template${index}_valid55.json"
  report="${report_dir}/template${index}.json"
  intermediate="${result_dir}/template${index}_intermediate.json"
  log="${log_dir}/template${index}.log"
  if [[ -s "${output}" || -s "${report}" ]]; then
    echo "q-extension template=${index} already complete"
    continue
  fi
  nice -n 10 "${python_bin}" record_search/sat_repair.py \
    "${corpus}" "${output}" \
    --n 15 \
    --network-index "$((10#${index}))" \
    --max-changes 4 \
    --mutable-positions "${positions}" \
    --counterexamples 64 \
    --iterations 200 \
    --best-effort-output "${intermediate}" \
    --report "${report}" \
    > "${log}" 2>&1 &
  children+=("$!")
  echo "q-extension template=${index} pid=$!"
done

queue_status=0
for child in "${children[@]}"; do
  wait "${child}"
  child_status=$?
  if [[ "${child_status}" -ne 0 && "${child_status}" -ne 1 &&
        "${child_status}" -ne 3 ]]; then
    queue_status="${child_status}"
  fi
done

if find "${result_dir}" -maxdepth 1 -name '*_valid55.json' \
    -type f -size +0c | grep -q .; then
  echo "Q-EXTENSION RECORD CANDIDATE FOUND"
  exit 10
fi
echo "q-extension SAT queue completed without a record"
exit "${queue_status}"
