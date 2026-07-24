#!/bin/bash
set -euo pipefail

parent_corpus="${1:?verified size-71 parent corpus filename is required}"
run_label="${2:?run label is required}"
shards="${3:-4}"
cuts_csv="${4:-68}"
if [[ "${parent_corpus}" == */* || "${run_label}" == */* ]]; then
  echo "parent corpus and run label must be plain filename components" >&2
  exit 2
fi
if [[ ! "${shards}" =~ ^[1-9][0-9]*$ ]]; then
  echo "shard count must be positive" >&2
  exit 2
fi

IFS=, read -r -a cuts <<< "${cuts_csv}"
for cut in "${cuts[@]}"; do
  if [[ ! "${cut}" =~ ^[0-9]+$ || "${cut}" -gt 69 ]]; then
    echo "cuts must be comma-separated integers no greater than 69" >&2
    exit 2
  fi
done

repo_dir=/workspace/sortingnets-record-search
parents="record_search/seeds/${parent_corpus}"
python_bin="${repo_dir}/.venv-rl/bin/python"
cd "${repo_dir}"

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

names=(attention_v2 attention_v3)
epochs=(20 28)
seeds=(457268710 458268710)
for index in "${!names[@]}"; do
  name="${names[index]}"
  epoch="${epochs[index]}"
  seed="${seeds[index]}"
  checkpoint="record_search/n17_q_policy_${name}/model/checkpoint_epoch${epoch}.pt"
  run_dir="record_search/n17_q_policy_${name}_${run_label}"
  mkdir -p \
    "${run_dir}/samples" \
    "${run_dir}/near" \
    "${run_dir}/frontier"

  for cut in "${cuts[@]}"; do
    output="${run_dir}/samples/deleted_cut${cut}_sharded${shards}.json"
    near="${run_dir}/near/deleted_cut${cut}_sharded${shards}.json"
    frontier="${run_dir}/frontier/deleted_cut${cut}_sharded${shards}.json"
    if [[ -s "${output}" && -s "${frontier}" ]]; then
      echo "${name} ${run_label} cut=${cut} already completed"
      continue
    fi
    record_search/run_q_policy_sample_shards.sh \
      "${checkpoint}" \
      "${output}" \
      "${parents}" \
      "${near}" \
      "${frontier}" \
      "${episodes}" \
      "${shards}" \
      "$((seed + cut))" \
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
      --beam-score-mode q-value \
      --frontier-per-episode 64 \
      --frontier-limit 8192 \
      --frontier-save-every 64 \
      --stop-at-record-length \
      --device cuda \
      --log-every 16
    if "${python_bin}" - "${output}" <<'PY'
import json
import sys

value = json.load(open(sys.argv[1]))
raise SystemExit(0 if value else 1)
PY
    then
      if "${python_bin}" record_search/verifier.py "${output}" \
          --n 17 --expect-length 70 --scalar; then
        echo "Q-POLICY RECORD CANDIDATE FOUND ${name} ${run_label} cut=${cut}"
        exit 10
      fi
      echo "Q-policy/scalar disagreement on non-empty success corpus" >&2
      exit 3
    fi
  done
done

echo "n17 attention feedback sweeps exhausted"
