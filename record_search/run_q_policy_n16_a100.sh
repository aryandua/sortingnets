#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n16_q_policy"
dataset="${run_dir}/n16_demonstrations_v1.npz"
model_dir="${run_dir}/model"
parent_corpus=record_search/seeds/n16_snapshot_60.json
parent_count=74
mkdir -p "${run_dir}/samples" "${run_dir}/near" "${run_dir}/frontier"
cd "${repo_dir}"

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py \
    build-demonstrations "${dataset}" \
    "${parent_corpus}" \
    --n 16 \
    --parent-length 60 \
    --commuted-variants 0 \
    --seed 232268642
fi

epsilons=(0 0.02 0.05 0.10)
temperatures=(0 0.05 0.15 0.30)

sample_policy() {
  label="$1"
  slot="$2"
  episodes="$3"
  salt="$4"
  prefix_mode="$5"
  perturb_probability="$6"
  beam_width="$7"
  beam_actions="$8"
  prefix_min="${9:-0}"
  prefix_max="${10:-18}"
  stop_at_record="${11:-0}"
  frontier_per_episode="${12:-8}"
  frontier_limit="${13:-4096}"
  output="${run_dir}/samples/${label}.json"
  near_output="${run_dir}/near/${label}.json"
  frontier_output="${run_dir}/frontier/${label}.json"
  if [[ -e "${output}" ]]; then
    return
  fi
  stop_args=()
  if [[ "${stop_at_record}" -eq 1 ]]; then
    stop_args+=(--stop-at-record-length)
  fi
  "${python_bin}" record_search/q_policy_search.py sample \
    "${model_dir}/latest.pt" \
    "${output}" \
    "${parent_corpus}" \
    --near-output "${near_output}" \
    --frontier-output "${frontier_output}" \
    --n 16 \
    --parent-length 60 \
    --record-length 59 \
    --episodes "${episodes}" \
    --max-steps 60 \
    --prefix-mode "${prefix_mode}" \
    --prefix-min "${prefix_min}" \
    --prefix-max "${prefix_max}" \
    --prefix-perturb-probability "${perturb_probability}" \
    --epsilon "${epsilons[slot]}" \
    --temperature "${temperatures[slot]}" \
    --top-k 8 \
    --beam-width "${beam_width}" \
    --beam-actions "${beam_actions}" \
    --frontier-per-episode "${frontier_per_episode}" \
    --frontier-limit "${frontier_limit}" \
    --frontier-save-every 64 \
    "${stop_args[@]}" \
    --device cuda \
    --log-every 8 \
    --seed "$((234268642 + salt * 7919 + slot * 101))"
}

for milestone in 10 15 20 25 30; do
  train_args=(
    "${dataset}"
    "${model_dir}"
    --device cuda
    --embed-dim 512
    --hidden-dims 512,512
    --epochs "${milestone}"
    --save-every 5
    --batch-size 64
    --learning-rate 0.0003
    --policy-weight 1.0
    --seed 233268642
  )
  if [[ -s "${model_dir}/latest.pt" ]]; then
    train_args+=(--resume "${model_dir}/latest.pt")
  fi
  "${python_bin}" record_search/q_policy_search.py train "${train_args[@]}"

  slot=$(((milestone / 5 - 1) % ${#epsilons[@]}))
  sample_policy \
    "milestone_${milestone}" "${slot}" 16 "${milestone}" \
    mixed 0.5 64 4

  for cut in 58 57 56 55 54 53 52; do
    beam_width=64
    beam_actions=8
    if [[ "${cut}" -eq 58 ]]; then
      beam_width=120
      beam_actions=120
    elif [[ "${cut}" -eq 57 ]]; then
      beam_width=128
      beam_actions=32
    elif [[ "${cut}" -eq 56 ]]; then
      beam_width=128
      beam_actions=16
    fi
    sample_policy \
      "deep_suffix_wide_${milestone}_cut_${cut}" 0 \
      "${parent_count}" \
      "$((500 + milestone * 10 + cut))" \
      parent-grid 0 "${beam_width}" "${beam_actions}" \
      "${cut}" "${cut}" 1 64 16384
  done

  perturb_passes=4
  for cut in 56 54 52; do
    sample_policy \
      "deep_suffix_perturbed_${milestone}_cut_${cut}" 2 \
      "$((parent_count * perturb_passes))" \
      "$((800 + milestone * 10 + cut))" \
      parent-grid 1 64 8 "${cut}" "${cut}" 1 64 16384
  done
done

run=0
while true; do
  slot=$((run % ${#epsilons[@]}))
  sample_policy \
    "run_${run}" "${slot}" 256 "$((1000 + run))" mixed 0.75 1 4
  run=$((run + 1))
done
