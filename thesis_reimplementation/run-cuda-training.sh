#!/usr/bin/env bash
# Run a bounded thesis training job in checkpointed slices.
set -euo pipefail
cd -- "$(dirname -- "$0")"
max_seconds=${1:-28800}
gate_mode=${2:---yield-on-use}
width=${3:-14}
if [[ ! $max_seconds =~ ^[1-9][0-9]*$ ]]; then
    printf 'Supply a positive maximum wall-clock runtime in seconds.\n' >&2
    exit 2
fi
if [[ $gate_mode != --yield-on-use && $gate_mode != --share-training ]]; then
    printf 'Choose --yield-on-use or --share-training.\n' >&2
    exit 2
fi
if [[ ! $width =~ ^([4-9]|1[0-4])$ ]]; then
    printf 'Choose a width between 4 and 14.\n' >&2
    exit 2
fi
output="results/train-n$width"
mkdir -p "$output"
exec 9>"$output/runner.lock"
if ! flock -n 9; then
    printf 'A training runner already owns this directory.\n' >&2
    exit 75
fi
printf '%s\n' "$$" > "$output/runner.pid"
child=
stop=0
shutdown() {
    stop=1
    if [[ -n $child ]]; then
        kill -TERM "$child" 2>/dev/null || true
    fi
}
trap shutdown INT TERM
trap 'rm -f "$output/runner.pid"' EXIT

while [[ $stop = 0 && $SECONDS -lt $max_seconds ]]; do
    remaining=$((max_seconds - SECONDS))
    limit=$((remaining < 900 ? remaining : 900))
    flags=()
    if [[ -f $output/latest.pt ]]; then
        flags+=(--resume)
    fi
    timestamp=$(date -u '+%Y%m%dT%H%M%S')
    gate="results/train-n$width-$timestamp-gate.log"
    ./gpu-when-idle.sh "$gate_mode" .venv/bin/python train.py --device cuda \
        --width "$width" --seed 1729 --backend optimized --matrix-pool --fused-adam \
        --seconds "$limit" --checkpoint-every 200 --log-every 25 \
        --policy-at 100 500 70000 100000 125000 150000 --output "$output" \
        "${flags[@]}" > "$gate" 2>&1 &
    child=$!
    status=0
    wait "$child" || status=$?
    if [[ $stop = 1 ]]; then
        wait "$child" || true
        exit 0
    fi
    child=
    if [[ $status = 0 ]]; then
        outcome=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["stop"])' "$output/summary.json")
        printf '%s slice %s %s\n' "$timestamp" "$outcome" "$gate"
        if [[ $outcome = episode_limit || $outcome = verified_target ]]; then
            exit 0
        fi
    elif [[ $status = 75 ]]; then
        rm -f "$gate"
    else
        printf '%s failed with status %s. See %s.\n' "$timestamp" "$status" "$gate" >&2
        exit "$status"
    fi
    sleep 15
done
