#!/bin/bash
set -euo pipefail

checkpoint="${1:?checkpoint is required}"
output="${2:?success output is required}"
parents="${3:?parent corpus is required}"
near_output="${4:?near output is required}"
frontier_output="${5:?frontier output is required}"
episodes="${6:?total episode count is required}"
shards="${7:?shard count is required}"
seed_base="${8:?seed base is required}"
shift 8

frontier_per_mask=1
cpu_threads="${Q_POLICY_CPU_THREADS_PER_SHARD:-1}"
extra_args=("$@")
for ((index = 0; index < ${#extra_args[@]}; index++)); do
  argument="${extra_args[index]}"
  if [[ "${argument}" == "--frontier-per-mask" ]]; then
    next=$((index + 1))
    if [[ "${next}" -ge "${#extra_args[@]}" ]]; then
      echo "--frontier-per-mask requires a value" >&2
      exit 2
    fi
    frontier_per_mask="${extra_args[next]}"
  elif [[ "${argument}" == --frontier-per-mask=* ]]; then
    frontier_per_mask="${argument#*=}"
  fi
done
if [[ ! "${frontier_per_mask}" =~ ^[1-9][0-9]*$ ]]; then
  echo "frontier per-mask count must be positive" >&2
  exit 2
fi
if [[ ! "${cpu_threads}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Q_POLICY_CPU_THREADS_PER_SHARD must be positive" >&2
  exit 2
fi

if [[ "${episodes}" -lt 1 || "${shards}" -lt 1 ||
      "${shards}" -gt "${episodes}" ]]; then
  echo "episodes/shards must be positive and shards cannot exceed episodes" >&2
  exit 2
fi

repo_dir=/workspace/sortingnets-record-search
python_bin="${repo_dir}/.venv-rl/bin/python"
frontier_name="$(basename "${frontier_output}")"
shard_root="$(
  dirname "${frontier_output}"
)/shards/${frontier_name%.json}"
mkdir -p "${shard_root}"
cd "${repo_dir}"

declare -a status_files=()
declare -a child_pids=()
declare -a success_files=()
declare -a near_files=()
declare -a frontier_files=()

for ((shard = 0; shard < shards; shard++)); do
  shard_dir="${shard_root}/shard${shard}"
  shard_success="${shard_dir}/successes.json"
  shard_near="${shard_dir}/near.json"
  shard_frontier="${shard_dir}/frontier.json"
  shard_status="${shard_dir}/exit.status"
  mkdir -p "${shard_dir}"
  success_files+=("${shard_success}")
  near_files+=("${shard_near}")
  frontier_files+=("${shard_frontier}")
  status_files+=("${shard_status}")

  if [[ -s "${shard_success}" &&
        -s "${shard_near}" &&
        -s "${shard_frontier}" ]]; then
    printf '0\n' > "${shard_status}"
    continue
  fi
  shard_episodes=0
  if [[ "${shard}" -lt "${episodes}" ]]; then
    shard_episodes="$(( (episodes - 1 - shard) / shards + 1 ))"
  fi
  rm -f "${shard_status}"
  (
    set +e
    sampler_pid=
    terminate_sampler() {
      if [[ -n "${sampler_pid}" ]] &&
          kill -0 "${sampler_pid}" 2>/dev/null; then
        kill -TERM "${sampler_pid}" 2>/dev/null || true
        wait "${sampler_pid}" 2>/dev/null || true
      fi
      exit 143
    }
    trap terminate_sampler INT TERM
    OPENBLAS_NUM_THREADS="${cpu_threads}" \
    OMP_NUM_THREADS="${cpu_threads}" \
    MKL_NUM_THREADS="${cpu_threads}" \
    NUMEXPR_NUM_THREADS="${cpu_threads}" \
    "${python_bin}" record_search/q_policy_search.py sample \
      "${checkpoint}" \
      "${shard_success}" \
      "${parents}" \
      --near-output "${shard_near}" \
      --frontier-output "${shard_frontier}" \
      --episodes "${shard_episodes}" \
      --episode-offset "${shard}" \
      --episode-stride "${shards}" \
      --seed "$((seed_base + shard))" \
      "$@" &
    sampler_pid=$!
    wait "${sampler_pid}"
    status=$?
    trap - INT TERM
    printf '%s\n' "${status}" > "${shard_status}"
    exit "${status}"
  ) &
  child_pids+=("$!")
done

cleanup_children() {
  for pid in "${child_pids[@]}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  wait || true
}
trap cleanup_children INT TERM

while true; do
  complete=0
  for status_file in "${status_files[@]}"; do
    if [[ ! -s "${status_file}" ]]; then
      continue
    fi
    complete=$((complete + 1))
    status="$(<"${status_file}")"
    if [[ "${status}" -eq 10 ]]; then
      echo "RECORD CANDIDATE FOUND in Q-policy shard"
      cleanup_children
      exit 10
    fi
    if [[ "${status}" -ne 0 ]]; then
      echo "Q-policy shard failed with status ${status}" >&2
      cleanup_children
      exit "${status}"
    fi
  done
  if [[ "${complete}" -eq "${shards}" ]]; then
    break
  fi
  sleep 1
done
wait
trap - INT TERM

"${python_bin}" record_search/merge_q_policy_shards.py \
  "${output}" \
  "${near_output}" \
  "${frontier_output}" \
  --success-files "${success_files[@]}" \
  --near-files "${near_files[@]}" \
  --frontier-files "${frontier_files[@]}" \
  --frontier-limit 32768 \
  --frontier-per-mask "${frontier_per_mask}"
