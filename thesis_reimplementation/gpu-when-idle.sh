#!/usr/bin/env bash
# Invoke this only after the coordinating chat has confirmed no active or imminent GPU work.
set -euo pipefail
cd -- "$(dirname -- "$0")"
watch=0
share=0
if [[ ${1:-} = --yield-on-use ]]; then
    watch=1
    shift
elif [[ ${1:-} = --share-training ]]; then
    share=1
    shift
fi
date -u '+%Y-%m-%dT%H:%M:%SZ'
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu --format=csv
if [[ $share = 1 ]]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
    if [[ ! $free =~ ^[0-9]+$ || $free -lt 2048 ]]; then
        printf 'Shared training needs 2 GiB of free GPU memory. Available MiB: %s\n' "$free" >&2
        exit 75
    fi
    printf 'Shared training, %s MiB available before launch.\n' "$free"
else
    apps=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
    if [[ -n ${apps//[[:space:]]/} ]]; then
        printf 'GPU has running compute processes:\n%s\n' "$apps" >&2
        exit 75
    fi
    usage=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    if [[ ${usage//[[:space:]]/} != 0,0 ]]; then
        printf 'GPU memory or utilization is nonzero:\n%s\n' "$usage" >&2
        exit 75
    fi
fi
printf 'Launching'; printf ' %q' "$@"; printf '\n'
export PYTHONDONTWRITEBYTECODE=1
if [[ $watch = 0 ]]; then
    exec "$@"
fi

"$@" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null || true' INT TERM
while kill -0 "$child" 2>/dev/null; do
    sleep 1
    if ! apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits); then
        printf 'Could not read GPU occupancy. Requesting a checkpoint.\n' >&2
        kill -TERM "$child" 2>/dev/null || true
        break
    fi
    count=$(awk 'NF {n++} END {print n+0}' <<< "$apps")
    if [[ $count -gt 1 ]]; then
        printf 'Another GPU process appeared. Requesting a checkpoint.\n' >&2
        kill -TERM "$child" 2>/dev/null || true
        break
    fi
done
wait "$child"
