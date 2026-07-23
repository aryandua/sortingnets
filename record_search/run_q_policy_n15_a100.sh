#!/bin/bash
set -euo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

repo_dir=/workspace/sortingnets-record-search
search_dir="${repo_dir}/record_search"
python_bin="${repo_dir}/.venv-rl/bin/python"
run_dir="${search_dir}/n15_q_policy"
dataset="${run_dir}/n15_demonstrations.npz"
model_dir="${run_dir}/model"
mkdir -p "${run_dir}/samples" "${run_dir}/near"
cd "${repo_dir}"

if [[ ! -s "${dataset}" ]]; then
  "${python_bin}" record_search/q_policy_search.py \
    build-demonstrations "${dataset}" \
    record_search/seeds/n15_multilevel_56.json \
    --n 15 \
    --parent-length 56 \
    --commuted-variants 0 \
    --seed 217268642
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
  output="${run_dir}/samples/${label}.json"
  near_output="${run_dir}/near/${label}.json"
  if [[ -e "${output}" ]]; then
    return
  fi
  "${python_bin}" record_search/q_policy_search.py sample \
    "${model_dir}/latest.pt" \
    "${output}" \
    record_search/seeds/n15_multilevel_56.json \
    --near-output "${near_output}" \
    --n 15 \
    --parent-length 56 \
    --record-length 55 \
    --episodes "${episodes}" \
    --max-steps 56 \
    --prefix-mode "${prefix_mode}" \
    --prefix-max 16 \
    --prefix-perturb-probability "${perturb_probability}" \
    --epsilon "${epsilons[slot]}" \
    --temperature "${temperatures[slot]}" \
    --top-k 8 \
    --beam-width "${beam_width}" \
    --beam-actions 4 \
    --device cuda \
    --log-every 16 \
    --seed "$((219268642 + salt * 7919 + slot * 101))"
}

for milestone in 5 10 15 20 25 30; do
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
    --seed 218268642
  )
  if [[ -s "${model_dir}/latest.pt" ]]; then
    train_args+=(--resume "${model_dir}/latest.pt")
  fi
  "${python_bin}" record_search/q_policy_search.py train "${train_args[@]}"
  slot=$(((milestone / 5 - 1) % ${#epsilons[@]}))
  if [[ "${milestone}" -le 10 ]]; then
    prefix_mode=parent
    perturb_probability=0
  elif [[ "${milestone}" -le 20 ]]; then
    prefix_mode=parent
    perturb_probability=0.25
  else
    prefix_mode=mixed
    perturb_probability=0.75
  fi
  sample_policy \
    "milestone_${milestone}" "${slot}" 16 "${milestone}" \
    "${prefix_mode}" "${perturb_probability}" 64
done

run=0
while true; do
  slot=$((run % ${#epsilons[@]}))
  sample_policy \
    "run_${run}" "${slot}" 256 "$((1000 + run))" mixed 0.75 1
  run=$((run + 1))
done
