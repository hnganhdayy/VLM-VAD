#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python="${VLM_VAD_PYTHON:-/opt/vlm-vad-venv/bin/python}"
if [[ -z "${VLM_VAD_PYTHON:-}" && -x .venv/bin/python ]]; then
  python=.venv/bin/python
fi
if [[ ! -x "$python" ]]; then
  echo "Khong tim thay moi truong Python: $python" >&2
  exit 1
fi
if ! curl --connect-timeout 3 --max-time 5 -fsS http://127.0.0.1:11437/api/tags >/dev/null; then
  echo "Ollama chua chay. Thu: sudo systemctl start ollama" >&2
  exit 1
fi
exec "$python" scripts/demo.py --config configs/ubuntu_ollama.yaml "$@"
