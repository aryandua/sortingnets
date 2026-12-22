#!/usr/bin/env bash
# Run the thesis transfer tests as their width-14 policy checkpoints arrive.
set -euo pipefail
cd -- "$(dirname -- "$0")"

checkpoints=${1:-results/train-n14}
output=${2:-results/transfer}
max_seconds=${3:-86400}
python=${PYTHON_BIN:-.venv/bin/python}
if [[ ! $max_seconds =~ ^[1-9][0-9]*$ ]]; then
    printf 'Supply a positive maximum checkpoint wait in seconds.\n' >&2
    exit 2
fi
if [[ $checkpoints = "$output" ]]; then
    printf 'Choose a separate output directory for the transfer tests.\n' >&2
    exit 2
fi
mkdir -p "$output"

run_eval() {
    local episode=$1 experiment=$2
    local checkpoint="$checkpoints/policy-$episode.pt"
    local result="$output/$episode-$experiment"
    if [[ -f $result/complete || ! -f $checkpoint ]]; then
        return
    fi
    mkdir -p "$result"
    local args=("$experiment" --checkpoint "$checkpoint" --seed 177 --device cpu
                --threads 1 --pooling embedding-bag --output "$result")
    if [[ $experiment = published ]]; then
        args+=(--published data/knuth-green-14.json)
    fi
    printf '%s Starting %s with episode %s\n' "$(date -u '+%FT%TZ')" "$experiment" "$episode"
    "$python" -B evaluate.py "${args[@]}" >> "$result/run.log" 2>&1
    date -u '+%FT%TZ' > "$result/complete"
}

while (( SECONDS < max_seconds )); do
    run_eval 70000 published
    run_eval 70000 zero-shot
    run_eval 70000 fixed-prefix
    for episode in 100000 125000 150000; do
        run_eval "$episode" published
    done
    if [[ -f $output/70000-published/complete && -f $output/70000-zero-shot/complete \
        && -f $output/70000-fixed-prefix/complete && -f $output/100000-published/complete \
        && -f $output/125000-published/complete && -f $output/150000-published/complete ]]; then
        exit 0
    fi
    remaining=$((max_seconds - SECONDS))
    if (( remaining > 0 )); then
        sleep "$((remaining < 30 ? remaining : 30))"
    fi
done
printf 'The transfer runner reached its wait limit. Completed results are in %s.\n' "$output"
