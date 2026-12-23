#!/usr/bin/env bash
set -eu

case "${1:-}" in
    train|evaluate) phase=$1 ;;
    *) echo "Usage: bash scripts/run_all.sh train|evaluate" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/.."
mkdir -p logs
domains=(aqua gsm8k mmlu multiarith svamp humaneval ds1000)
pids=()
for gpu in "${!domains[@]}"; do
    domain=${domains[$gpu]}
    CUDA_VISIBLE_DEVICES=$gpu python -m "experiments.$phase" "$domain" \
        --checkpoint "checkpoints/$domain.pt" > "logs/${phase}_${domain}.log" 2>&1 &
    pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"