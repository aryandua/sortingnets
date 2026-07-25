#!/bin/bash
set -euo pipefail

checkpoint="${1:?Q-policy checkpoint path is required}"
parent_corpus="${2:?verified size-71 parent corpus filename is required}"
run_label="${3:?run label is required}"
shards="${4:-16}"
cut="${5:-68}"
seed_base="${6:-500268710}"
shift "$(( $# < 6 ? $# : 6 ))"

if [[ "${checkpoint}" == /* || "${checkpoint}" == *".."* ||
      "${parent_corpus}" == */* || "${run_label}" == */* ]]; then
  echo "checkpoint must be repository-relative; corpus/tag must be plain" >&2
  exit 2
fi
if [[ ! "${shards}" =~ ^[1-9][0-9]*$ ||
      ! "${cut}" =~ ^[0-9]+$ || "${cut}" -gt 69 ||
      ! "${seed_base}" =~ ^[0-9]+$ ]]; then
  echo "shards must be positive, cut <= 69, and seed nonnegative" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
parents="record_search/seeds/${parent_corpus}"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="record_search/${run_label}"
output="${run_dir}/samples/deleted_cut${cut}_sharded${shards}.json"
near="${run_dir}/near/deleted_cut${cut}_sharded${shards}.json"
frontier="${run_dir}/frontier/deleted_cut${cut}_sharded${shards}.json"
frontier_per_mask="${Q_POLICY_FRONTIER_PER_MASK:-4}"
beam_genotypes_per_state="${Q_POLICY_BEAM_GENOTYPES_PER_STATE:-2}"
frontier_save_every="${Q_POLICY_FRONTIER_SAVE_EVERY:-256}"

cd "${repo_dir}"
if [[ ! -s "${checkpoint}" || ! -s "${parents}" ]]; then
  echo "checkpoint or parent corpus is missing" >&2
  exit 2
fi
episodes="$(
  "${python_bin}" - "${parents}" <<'PY'
import json
import sys

print(len(json.load(open(sys.argv[1]))))
PY
)"
if [[ "${episodes}" -lt 1 ]]; then
  echo "feedback parent corpus is empty" >&2
  exit 2
fi
if [[ ! "${frontier_per_mask}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_POLICY_FRONTIER_PER_MASK must be positive" >&2
  exit 2
fi
if [[ ! "${beam_genotypes_per_state}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_POLICY_BEAM_GENOTYPES_PER_STATE must be positive" >&2
  exit 2
fi
if [[ ! "${frontier_save_every}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_POLICY_FRONTIER_SAVE_EVERY must be positive" >&2
  exit 2
fi
mkdir -p "${run_dir}/samples" "${run_dir}/near" "${run_dir}/frontier"

if [[ ! -s "${output}" || ! -s "${frontier}" ]]; then
  record_search/run_q_policy_sample_shards.sh \
    "${checkpoint}" \
    "${output}" \
    "${parents}" \
    "${near}" \
    "${frontier}" \
    "${episodes}" \
    "${shards}" \
    "${seed_base}" \
    --trusted-parents \
    --n 17 \
    --parent-length 71 \
    --record-length 70 \
    --max-steps 70 \
    --prefix-mode parent-grid \
    --prefix-min "${cut}" \
    --prefix-max "${cut}" \
    --prefix-perturb-probability 0 \
    --prefix-deletion-probability 1 \
    --prefix-deletions 1 \
    --parent-commutations 16 \
    --beam-width 64 \
    --beam-actions 8 \
    --beam-genotypes-per-state "${beam_genotypes_per_state}" \
    --beam-score-mode q-value \
    --frontier-per-episode 64 \
    --frontier-per-mask "${frontier_per_mask}" \
    --frontier-limit 32768 \
    --frontier-save-every "${frontier_save_every}" \
    --stop-at-record-length \
    --device cuda \
    --log-every 16 \
    "$@"
fi

if "${python_bin}" - "${output}" <<'PY'
import json
import sys

raise SystemExit(0 if json.load(open(sys.argv[1])) else 1)
PY
then
  if "${python_bin}" record_search/verifier.py "${output}" \
      --n 17 --expect-length 70 --scalar; then
    echo "Q-POLICY RECORD CANDIDATE FOUND ${run_label} cut=${cut}"
    exit 10
  fi
  echo "Q-policy/scalar disagreement on non-empty success corpus" >&2
  exit 3
fi

echo "n17 checkpoint feedback exhausted without a record: ${run_label}"
