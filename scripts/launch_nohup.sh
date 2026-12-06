#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${PADMTL_ROOT:-/mnt/padmtl}"
mkdir -p "$ROOT/logs/padmtl"
# The queue itself locks its log directory and checks occupied GPUs.
nohup python -u scripts/run_queue.py --config configs/suite.json --gpus "${GPUS:-0}" --runs "${RUNS:-M00_full}" --execute > "$ROOT/logs/padmtl/launcher.log" 2>&1 < /dev/null &
echo "Queue PID: $!"
echo "Log: $ROOT/logs/padmtl/launcher.log"
