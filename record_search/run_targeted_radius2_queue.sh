#!/bin/bash
set -euo pipefail

binary="${1:?GPU binary is required}"
corpus_name="${2:?template corpus filename is required}"
run_tag="${3:?run tag is required}"
seed_base="${4:?seed base is required}"
if [[ "${binary}" == */* || "${corpus_name}" == */* ||
      "${run_tag}" == */* ]]; then
  echo "arguments must be plain filename components" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
corpus="${search_dir}/candidates/${corpus_name}"
run_root="${search_dir}/${run_tag}"
mkdir -p "${run_root}"
cd "${search_dir}"

mapfile -t jobs < <(
  python3 - "${corpus}" <<'PY'
import json
import sys

for index, candidate in enumerate(json.load(open(sys.argv[1]))):
    positions = ",".join(map(str, candidate["mutable_positions"]))
    print(f"{index}|{positions}")
PY
)

for entry in "${jobs[@]}"; do
  index="${entry%%|*}"
  positions="${entry#*|}"
  output="${run_root}/template${index}"
  if [[ -s "${output}/status.json" ]]; then
    echo "targeted radius2 template=${index} already complete"
    continue
  fi
  set +e
  "./${binary}" \
    --candidates "${corpus}" \
    --candidate-index "${index}" \
    --output "${output}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 1 \
    --skip-radius1 \
    --intensify-centers 1 \
    --genotype-centers \
    --radius2-positions "${positions}" \
    --seed "$((seed_base + index))"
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
      echo "TARGETED RADIUS2 RECORD CANDIDATE FOUND template=${index}"
      exit 10
    fi
    echo "GPU/scalar disagreement on targeted radius2 candidate" >&2
    exit 3
  fi
  if [[ "${search_status}" -eq 10 ]]; then
    echo "GPU reported a record without a valid saved candidate" >&2
    exit 3
  fi
done

echo "targeted radius2 queue completed without a record"
