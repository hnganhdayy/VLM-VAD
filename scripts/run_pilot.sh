#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/prepare_pilot.py
manifest=data/ucf_pilot/pilot.csv
for variant in baseline review_7b; do
    out=runs/ucf6_$variant
    if [[ "$variant" == baseline ]]; then out=runs/ucf6_base; fi
    python -m vlm_vad run --manifest "$manifest" --config "configs/ubuntu_$variant.yaml" --output "$out" --resume
    python -m vlm_vad evaluate --manifest "$manifest" --predictions "$out/predictions" --output "$out/metrics.json"
    if [[ "$variant" == baseline ]]; then python scripts/ablate_pilot.py; fi
done
