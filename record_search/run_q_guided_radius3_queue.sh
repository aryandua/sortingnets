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
    print(f"{index}|{candidate['pool_file']}")
PY
)

for entry in "${jobs[@]}"; do
  index="${entry%%|*}"
  pool_file="${entry#*|}"
  output="${run_root}/template${index}"
  if [[ -s "${output}/status.json" ]]; then
    echo "Q-guided radius3 template=${index} already complete"
    continue
  fi
  "./${binary}" \
    --candidates "${corpus}" \
    --candidate-index "${index}" \
    --output "${output}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 1 \
    --skip-radius1 \
    --intensify-centers 0 \
    --radius3-centers 1 \
    --radius3-action-pools "${pool_file}" \
    --genotype-centers \
    --seed "$((seed_base + index))"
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
      echo "Q-GUIDED RADIUS3 RECORD CANDIDATE FOUND template=${index}"
      exit 10
    fi
    echo "GPU/scalar disagreement on Q-guided radius3 candidate" >&2
    exit 3
  fi
done

echo "Q-guided radius3 queue completed without a record"
