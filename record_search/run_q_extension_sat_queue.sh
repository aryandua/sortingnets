#!/bin/bash
set -uo pipefail

repo_dir="${SORTINGNETS_REPO:-/home/aryan/sortingnets}"
research_dir="${SORTINGNETS_RESEARCH:-/home/aryan/research/sortingnets}"
python_bin="${SAT_PYTHON:-${research_dir}/.venv-sat/bin/python}"
extension_length="${Q_EXTENSION_LENGTH:-55}"
n="${Q_EXTENSION_N:-15}"
record_length="${Q_EXTENSION_RECORD_LENGTH:-$((extension_length - 1))}"
tag="${Q_EXTENSION_TAG:-n${n}_q_extension${extension_length}}"
corpus="${Q_EXTENSION_CORPUS:-${repo_dir}/record_search/candidates/${tag}_templates.json}"
result_dir="${research_dir}/candidates/${tag}"
report_dir="${research_dir}/sat_reports/${tag}"
log_dir="${research_dir}/logs/${tag}"
workers="${Q_EXTENSION_WORKERS:-4}"
nice_level="${Q_EXTENSION_NICE:-10}"
if ! [[ "${workers}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_EXTENSION_WORKERS must be a positive integer" >&2
  exit 2
fi
if ! [[ "${n}" =~ ^[0-9]+$ ]] || ((n < 2)); then
  echo "Q_EXTENSION_N must be an integer of at least 2" >&2
  exit 2
fi
if ! [[ "${record_length}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_EXTENSION_RECORD_LENGTH must be a positive integer" >&2
  exit 2
fi
mkdir -p "${result_dir}" "${report_dir}" "${log_dir}"
cd "${repo_dir}"

mapfile -t jobs < <(
  "${python_bin}" - "${corpus}" <<'PY'
import json
import sys

for index, candidate in enumerate(json.load(open(sys.argv[1]))):
    positions = ",".join(map(str, candidate["mutable_positions"]))
    print(f"{index:02d}|{len(candidate['mutable_positions'])}|{positions}")
PY
)

children=()
queue_status=0
stop_children() {
  if [[ "${#children[@]}" -gt 0 ]]; then
    kill -TERM "${children[@]}" 2>/dev/null || true
  fi
}
trap stop_children TERM INT

check_record() {
  if [[ "${extension_length}" -le "${record_length}" ]] &&
      find "${result_dir}" -maxdepth 1 \
      -name "*_valid${extension_length}.json" \
      -type f -size +0c | grep -q .; then
    echo "Q-EXTENSION RECORD CANDIDATE FOUND"
    exit 10
  fi
}

wait_one() {
  completed_pid=
  child_status=0
  wait -n -p completed_pid "${children[@]}" || child_status=$?
  if [[ "${child_status}" -ne 0 && "${child_status}" -ne 1 &&
        "${child_status}" -ne 3 ]]; then
    queue_status="${child_status}"
  fi
  remaining=()
  for child in "${children[@]}"; do
    if [[ "${child}" != "${completed_pid}" ]]; then
      remaining+=("${child}")
    fi
  done
  children=("${remaining[@]}")
  check_record
}

for entry in "${jobs[@]}"; do
  index="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_max_changes="${remainder%%|*}"
  positions="${remainder#*|}"
  output="${result_dir}/template${index}_valid${extension_length}.json"
  report="${report_dir}/template${index}.json"
  intermediate="${result_dir}/template${index}_intermediate.json"
  log="${log_dir}/template${index}.log"
  if [[ -s "${output}" || -s "${report}" ]]; then
    echo "q-extension template=${index} already complete"
    continue
  fi
  OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 \
  nice -n "${nice_level}" "${python_bin}" record_search/sat_repair.py \
    "${corpus}" "${output}" \
    --n "${n}" \
    --network-index "$((10#${index}))" \
    --max-changes "${candidate_max_changes}" \
    --mutable-positions "${positions}" \
    --counterexamples 64 \
    --iterations 200 \
    --best-effort-output "${intermediate}" \
    --report "${report}" \
    > "${log}" 2>&1 &
  children+=("$!")
  echo "q-extension template=${index} pid=$!"
  if [[ "${#children[@]}" -ge "${workers}" ]]; then
    wait_one
  fi
done

while [[ "${#children[@]}" -gt 0 ]]; do
  wait_one
done

incomplete=()
for entry in "${jobs[@]}"; do
  index="${entry%%|*}"
  output="${result_dir}/template${index}_valid${extension_length}.json"
  report="${report_dir}/template${index}.json"
  if [[ ! -s "${output}" && ! -s "${report}" ]]; then
    incomplete+=("${index}")
  fi
done
if [[ "${#incomplete[@]}" -gt 0 ]]; then
  echo "SAT workers exited without result artifacts: ${incomplete[*]}" >&2
  exit 4
fi

echo "q-extension SAT queue completed without a record"
exit "${queue_status}"
