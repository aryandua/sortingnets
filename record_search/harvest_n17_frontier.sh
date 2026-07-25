#!/bin/bash
set -euo pipefail

frontier="${1:?merged size-70 frontier path is required}"
known="${2:?known size-70 corpus path is required}"
novel_output="${3:?novel size-70 output path is required}"
parent_output="${4:?valid size-71 parent output path is required}"
workers="${5:-16}"
if [[ ! "${workers}" =~ ^[1-9][0-9]*$ ]]; then
  echo "workers must be positive" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
cd "${repo_dir}"

if [[ ! -s "${novel_output}" ]]; then
  .venv-rl/bin/python record_search/extract_novel_frontier.py \
    "${novel_output}" \
    "${frontier}" \
    --known "${known}" \
    --n 17 \
    --length 70 \
    --failures 2 \
    --trusted-frontier-scores \
    --workers "${workers}"
fi

if [[ ! -s "${parent_output}" ]]; then
  .venv-rl/bin/python record_search/complete_candidate_insertions.py \
    "${novel_output}" \
    "${parent_output}" \
    --n 17 \
    --length 70 \
    --workers "${workers}"
fi

.venv-rl/bin/python - \
  "${novel_output}" "${parent_output}" <<'PY'
import json
import sys

print(
    "novel_basins={} verified_parents={}".format(
        len(json.load(open(sys.argv[1]))),
        len(json.load(open(sys.argv[2]))),
    )
)
PY
