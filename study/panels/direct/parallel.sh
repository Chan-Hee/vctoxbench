#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${PB:=python}"
IFS=',' read -ra cards <<< "${DEVICES:-0,1,2,3}"
jobs=()
mkdir -p runs results
for i in "${!cards[@]}"; do
    CUDA_VISIBLE_DEVICES="${cards[$i]}" "$PB" -u train_direct.py --worker "$i" --workers "${#cards[@]}" > "runs/worker_$i.log" 2>&1 &
    jobs+=("$!")
done
status=0
for pid in "${jobs[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
