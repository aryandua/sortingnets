#!/bin/bash
set -euo pipefail

binary="${1:?GPU binary is required}"
corpus_name="${2:?pivot corpus filename is required}"
run_tag="${3:?run tag is required}"
seed="${4:?seed is required}"
if [[ "${binary}" == */* || "${corpus_name}" == */* ||
      "${run_tag}" == */* ]]; then
  echo "arguments must be plain filename components" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
corpus="${search_dir}/candidates/${corpus_name}"
output="${search_dir}/${run_tag}"
mkdir -p "${output}"
cd "${search_dir}"

if [[ -s "${output}/status.json" ]]; then
  echo "pivoted radius2 search already complete"
  exit 0
fi

set +e
"./${binary}" \
  --candidates "${corpus}" \
  --output "${output}" \
  --population 8192 \
  --batch 131072 \
  --generations 1 \
  --checkpoint-every 1 \
  --intensify-centers 0 \
  --seed "${seed}"
search_status=$?
set -e
if [[ "${search_status}" -ne 0 &&
      "${search_status}" -ne 10 ]]; then
  exit "${search_status}"
fi
if [[ -s "${output}/best_candidate.json" ]] &&
    python3 - "${output}/best_candidate.json" <<'PY'
import json
import sys

raise SystemExit(0 if json.load(open(sys.argv[1]))["valid"] else 1)
PY
then
  if python3 verifier.py "${output}/best_candidate.json" \
      --n 17 --expect-length 70 --scalar |
      grep -q "valid=True"; then
    echo "PIVOTED RADIUS2 RECORD CANDIDATE FOUND"
    exit 10
  fi
  echo "GPU/scalar disagreement on pivoted radius2 candidate" >&2
  exit 3
fi
if [[ "${search_status}" -eq 10 ]]; then
  echo "GPU reported a record without a valid saved candidate" >&2
  exit 3
fi

echo "pivoted radius2 search completed without a record"
