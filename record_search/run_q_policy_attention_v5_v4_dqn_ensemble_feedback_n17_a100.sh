#!/bin/bash
set -euo pipefail

parent_corpus="${1:?verified size-71 parent corpus filename is required}"
run_label="${2:?run label is required}"
shards="${3:-16}"
cut="${4:-68}"
disagreement_weight="${5:-0.25}"
if [[ "${parent_corpus}" == */* || "${run_label}" == */* ]]; then
  echo "parent corpus and run label must be plain filename components" >&2
  exit 2
fi

primary=record_search/n17_q_policy_attention_v5/model/best_validation.pt
attention_member=record_search/n17_q_policy_attention_v4/model/best_validation.pt
dqn_member=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/latest.pt
best_dqn_member=record_search/n17_q_suffix_dqn_attention_v5_post1059_feedback_delta23682_parents/best_late_validation.pt
if [[ -s "${best_dqn_member}" ]]; then
  dqn_member="${best_dqn_member}"
fi
if [[ ! -s "${dqn_member}" ]]; then
  echo "final online-DQN checkpoint is missing" >&2
  exit 3
fi

# Per-state normalization makes the imitation-policy and Bellman-trained
# checkpoints commensurate.  The modest UCB bonus deliberately explores
# actions on which the independently trained policies disagree.
exec record_search/run_q_policy_checkpoint_feedback_n17_a100.sh \
  "${primary}" \
  "${parent_corpus}" \
  "n17_q_policy_attention_v5_v4_dqn_ensemble_${run_label}" \
  "${shards}" \
  "${cut}" \
  "$((515268710 + cut))" \
  --ensemble-checkpoint "${attention_member}" \
  --ensemble-checkpoint "${dqn_member}" \
  --ensemble-normalization zscore \
  --ensemble-disagreement-weight "${disagreement_weight}" \
  --beam-width 128 \
  --beam-actions 12 \
  --beam-score-mode cumulative-advantage
