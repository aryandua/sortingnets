#!/bin/bash
set -euo pipefail

parent_corpus="${1:?verified size-71 parent corpus filename is required}"
run_label="${2:?run label is required}"
shards="${3:-16}"
cut="${4:-68}"
if [[ "${parent_corpus}" == */* || "${run_label}" == */* ]]; then
  echo "parent corpus and run label must be plain filename components" >&2
  exit 2
fi

primary="record_search/n17_q_policy_attention_v5/model/best_validation.pt"
ensemble="record_search/n17_q_policy_attention_v4/model/best_validation.pt"

exec record_search/run_q_policy_checkpoint_feedback_n17_a100.sh \
  "${primary}" \
  "${parent_corpus}" \
  "n17_q_policy_attention_v5_v4_ensemble_${run_label}" \
  "${shards}" \
  "${cut}" \
  "$((501268710 + cut))" \
  --ensemble-checkpoint "${ensemble}"
