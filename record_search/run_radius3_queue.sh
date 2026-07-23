#!/bin/bash
set -uo pipefail

utils=/opt/supervisor-scripts/utils
. "${utils}/environment.sh"

search_dir=/workspace/sortingnets-record-search/record_search
queue_dir="${search_dir}/n14_radius3_queue"
mkdir -p "${queue_dir}"
cd "${search_dir}"

# Basin 01 is run separately before this queue. Basins with a
# score-preserving one-change neighbor are prioritized near the front.
jobs=(
  "06|1,7,12,13,16,21,25,32,35,44"
  "09|0,11,20,21,23,25,27,32,41,48"
  "11|0,2,8,13,14,15,19,26,27,28"
  "12|0,1,2,4,6,7,13,25,27,32"
  "10|4,12,17,21,22,24,29,32,34,49"
  "07|1,5,16,22,23,26,27,28,32,47"
  "08|0,3,4,6,16,18,27,29,31,46"
  "02|0,14,16,19,20,21,29,30,36,43"
  "03|12,13,16,21,28,30,32,35,38,47"
  "05|0,1,9,12,19,20,22,29,33,34"
  "00|2,5,18,19,21,22,26,29,37,42"
  "04|5,8,10,14,15,21,22,24,28,29"
)
evolved_jobs=(
  "00|0|0,1,7,10,18,28,33,37,38,47"
  "01|1|0,1,3,4,8,20,29,34,37,47"
  "02|2|0,1,2,4,17,21,29,33,37,47"
  "03|3|0,1,2,3,9,14,20,29,37,47"
  "05|5|0,1,4,10,12,28,33,37,38,47"
)
equivalent_g4_jobs=(
  "00|0|0,1,8,13,14,15,19,26,27,28"
  "03|3|0,1,2,4,13,15,20,23,29,34"
  "05|5|0,1,4,5,6,11,17,20,30,32"
  "13|13|18,22,24,28,30,31,35,36,40,46"
  "27|27|17,18,19,26,27,30,32,35,37,47"
)
multilevel_731_jobs=(
  "07|7|0,1,2,9,17,18,20,22,29,47"
)
sat_hybrid_jobs=(
  "06|6|0,1,2,4,17,21,23,25,32,49"
  "13|13|0,1,2,4,17,21,23,25,31,43"
  "20|20|1,6,7,8,19,21,23,27,38,42"
  "26|26|0,3,5,10,12,17,23,26,32,42"
)
sat_reheat_jobs=(
  "07|7|0,1,4,15,17,21,29,33,37,47"
  "09|9|3,9,20,25,30,32,37,38,40,47"
  "15|15|0,1,4,15,17,21,29,33,37,47"
  "19|19|0,3,9,15,23,27,30,32,40,46"
  "21|21|1,6,7,9,13,21,29,33,37,47"
  "23|23|1,6,7,10,13,21,29,33,37,47"
  "25|25|0,1,3,4,19,21,29,33,37,47"
  "29|29|1,6,7,10,15,21,29,35,36,47"
  "30|30|3,7,9,12,23,27,30,32,40,47"
  "32|32|1,3,4,8,15,24,40,41,42,49"
)
sat_reheat3_jobs=(
  "19|19|0,1,5,6,19,21,29,34,37,47"
)
cross_new_mask_jobs=(
  "00|0|0,2,4,8,10,17,29,34,37,47"
  "01|1|0,1,4,8,10,17,29,34,37,47"
  "02|2|0,1,4,8,10,17,29,34,37,47"
)
cross_equivalent_g1_jobs=(
  "00|0|1,2,4,8,10,17,29,34,37,47"
  "01|1|0,1,4,8,10,17,29,34,37,47"
  "02|2|0,1,4,8,10,17,29,34,37,47"
  "03|3|0,1,4,8,9,17,29,34,37,47"
)
sat_g4_jobs=(
  "00|0|0,1,2,3,16,18,21,22,26,32"
  "01|1|0,1,2,3,4,16,21,22,29,32"
  "02|2|0,1,2,5,9,18,21,27,28,31"
  "03|3|0,1,9,11,22,23,26,28,34,37"
)
sat_g4_equivalent_jobs=(
  "00|0|0,1,2,3,17,21,22,30,36,38"
  "01|1|0,1,2,3,4,16,21,22,29,32"
  "02|2|0,1,2,4,7,8,17,21,30,32"
  "03|3|0,1,2,5,9,18,21,27,28,31"
)
cross_completion_delta_jobs=(
  "00|0|0,1,8,9,12,14,15,22,25,40"
  "01|1|0,1,9,11,12,14,15,18,25,40"
  "02|2|0,1,2,16,21,29,34,37,39,47"
  "03|3|0,10,14,15,16,29,34,37,40,47"
)
all_merge2_jobs=(
  "00|0|0,2,4,7,10,12,15,18,25,40"
  "01|1|0,8,10,12,15,19,27,38,40,47"
  "02|2|0,2,5,6,8,15,20,24,34,47"
  "03|3|0,1,2,8,14,15,25,40,41,42"
  "04|4|0,1,2,4,11,14,15,20,25,33"
)
all_merge3_jobs=(
  "00|0|0,1,11,18,20,28,32,37,38,47"
  "01|1|4,8,10,14,17,21,29,33,37,47"
  "02|2|2,8,12,14,15,18,25,33,40,42"
  "03|3|1,2,4,8,9,12,14,25,40,49"
)

child_pid=
stop_child() {
  if [[ -n "${child_pid}" ]]; then
    kill -TERM "${child_pid}" 2>/dev/null || true
    wait "${child_pid}" 2>/dev/null || true
  fi
  exit 0
}
trap stop_child TERM INT

for entry in "${jobs[@]}"; do
  basin="${entry%%|*}"
  positions="${entry#*|}"
  run_dir="${queue_dir}/basin_${basin}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue basin=${basin} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting basin=${basin} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --seeds "${search_dir}/seeds/n14_basin${basin}_parent_51.json" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((144000000 + 10#${basin} * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD basin=${basin}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed basin=${basin} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed basin=${basin}"
done

for entry in "${evolved_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/evolved_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue evolved=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting evolved=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/n14_evolved_best3_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((146000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD evolved=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed evolved=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed evolved=${label}"
done

for entry in "${equivalent_g4_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/equivalent_g4_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue equivalent_g4=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting equivalent_g4=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/n14_equivalent_g4_best_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((148000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD equivalent_g4=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed equivalent_g4=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed equivalent_g4=${label}"
done

for entry in "${multilevel_731_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/multilevel_731_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue multilevel_731=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting multilevel_731=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/n14_multilevel_731_best3_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((149000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD multilevel_731=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed multilevel_731=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed multilevel_731=${label}"
done

for entry in "${sat_hybrid_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/sat_hybrid_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue sat_hybrid=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting sat_hybrid=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/n14_sat_hybrid_best3_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((150000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD sat_hybrid=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed sat_hybrid=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed sat_hybrid=${label}"
done

for entry in "${sat_reheat_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/sat_reheat_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue sat_reheat=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting sat_reheat=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/n14_sat_hybrid_reheat_best3_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((151000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD sat_reheat=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed sat_reheat=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed sat_reheat=${label}"
done

for entry in "${sat_reheat3_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/sat_reheat3_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue sat_reheat3=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting sat_reheat3=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_sat_hybrid_reheat3_best3_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((152000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD sat_reheat3=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed sat_reheat3=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed sat_reheat3=${label}"
done

for entry in "${cross_new_mask_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/cross_new_mask_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue cross_new_mask=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting cross_new_mask=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_cross_new_mask_best3_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((155000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD cross_new_mask=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed cross_new_mask=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed cross_new_mask=${label}"
done

for entry in "${cross_equivalent_g1_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/cross_equivalent_g1_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue cross_equivalent_g1=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting cross_equivalent_g1=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_cross_equivalent_g1_new_mask_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((157000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD cross_equivalent_g1=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed cross_equivalent_g1=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed cross_equivalent_g1=${label}"
done

for entry in "${sat_g4_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/sat_g4_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue sat_g4=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting sat_g4=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_sat_g4_new_mask_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((159000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD sat_g4=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed sat_g4=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed sat_g4=${label}"
done

for entry in "${sat_g4_equivalent_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/sat_g4_equivalent_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue sat_g4_equivalent=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting sat_g4_equivalent=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_sat_g4_equivalent_g1_new_mask_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((165000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD sat_g4_equivalent=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed sat_g4_equivalent=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed sat_g4_equivalent=${label}"
done

for entry in "${cross_completion_delta_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/cross_completion_delta_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue cross_completion_delta=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting cross_completion_delta=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_cross_completion_delta_new_genotypes.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((168000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD cross_completion_delta=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed cross_completion_delta=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed cross_completion_delta=${label}"
done

for entry in "${all_merge2_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/all_merge2_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue all_merge2=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting all_merge2=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_all_merge2_new_mask_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((171000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD all_merge2=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed all_merge2=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed all_merge2=${label}"
done

for entry in "${all_merge3_jobs[@]}"; do
  label="${entry%%|*}"
  remainder="${entry#*|}"
  candidate_index="${remainder%%|*}"
  positions="${remainder#*|}"
  run_dir="${queue_dir}/all_merge3_${label}"
  completed="${run_dir}/radius3.completed"
  if [[ -e "${completed}" ]]; then
    echo "radius3 queue all_merge3=${label} already complete"
    continue
  fi

  mkdir -p "${run_dir}"
  echo "radius3 queue starting all_merge3=${label} index=${candidate_index} positions=${positions}"
  stdbuf -oL -eL ./gpu_search \
    --candidates "${search_dir}/candidates/n14_all_merge3_new_mask_basins.json" \
    --candidate-index "${candidate_index}" \
    --output "${run_dir}" \
    --population 8192 \
    --batch 131072 \
    --generations 1 \
    --checkpoint-every 25 \
    --intensify-centers 1 \
    --radius3-centers 1 \
    --radius3-positions "${positions}" \
    --seed "$((189000000 + candidate_index * 7919 + 20260723))" &
  child_pid=$!
  wait "${child_pid}"
  result=$?
  child_pid=

  if [[ "${result}" -eq 10 ]]; then
    echo "radius3 queue RECORD all_merge3=${label}"
    exit 10
  fi
  if [[ "${result}" -ne 0 ]]; then
    echo "radius3 queue failed all_merge3=${label} status=${result}" >&2
    exit "${result}"
  fi
  touch "${completed}"
  echo "radius3 queue completed all_merge3=${label}"
done

echo "radius3 all queued basin families exhausted without a record"
