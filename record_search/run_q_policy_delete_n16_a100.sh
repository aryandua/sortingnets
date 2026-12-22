#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
run_dir="${repo_dir}/record_search/n16_q_policy_delete"
model="${repo_dir}/record_search/n16_q_policy/model/latest.pt"
parents=record_search/seeds/n16_q_suffix_dqn_episode3900_novel_60.json
mkdir -p "${run_dir}/samples" "${run_dir}/near" "${run_dir}/frontier"
cd "${repo_dir}"

# Four deterministic passes over the 977 novel learned parents expose several
# different internal deletions from every valid length-60 lineage.
for cut in 56 54; do
  output="${run_dir}/samples/deleted_cut${cut}.json"
  if [[ -e "${output}" ]]; then
    continue
  fi
  beam_width=128
  beam_actions=16
  if [[ "${cut}" -eq 54 ]]; then
    beam_width=64
    beam_actions=8
  fi
  .venv-rl/bin/python record_search/q_policy_search.py sample \
    "${model}" \
    "${output}" \
    "${parents}" \
    --near-output "${run_dir}/near/deleted_cut${cut}.json" \
    --frontier-output "${run_dir}/frontier/deleted_cut${cut}.json" \
    --n 16 \
    --parent-length 60 \
    --record-length 59 \
    --episodes 3908 \
    --max-steps 59 \
    --prefix-mode parent-grid \
    --prefix-min "${cut}" \
    --prefix-max "${cut}" \
    --prefix-perturb-probability 0 \
    --prefix-deletion-probability 1 \
    --prefix-deletions 1 \
    --parent-commutations 32 \
    --beam-width "${beam_width}" \
    --beam-actions "${beam_actions}" \
    --frontier-per-episode 64 \
    --frontier-limit 16384 \
    --frontier-save-every 128 \
    --stop-at-record-length \
    --device cuda \
    --log-every 16 \
    --seed "$((291268642 + cut))"
done
