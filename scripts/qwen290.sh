#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p runs/qwen290
export PYTHONPATH="$PWD:$PWD/.runtime/learn"
exec >>runs/qwen290/worker.log 2>&1
for attempt in 1 2 3; do
    /opt/vlm-vad-venv/bin/python -u scripts/qwen290.py && break
    if [ "$attempt" = 3 ]; then exit 1; fi
    sleep 45
done
