#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec /opt/vlm-vad-venv/bin/python scripts/ubuntu_review.py "$@"
