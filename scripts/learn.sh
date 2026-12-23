#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python="${VLM_VAD_PYTHON:-/opt/vlm-vad-venv/bin/python}"
export PYTHONPATH="$PWD/.runtime/learn:$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == train ]]; then
    "$python" scripts/prepare_pilot.py --events
    "$python" scripts/prepare_pilot.py --events --extra
    "$python" scripts/training_data.py
    "$python" scripts/train_video.py
    "$python" scripts/test_context.py
    exec "$python" scripts/audit_video.py
fi
exec "$python" scripts/predict_video.py "$@"
