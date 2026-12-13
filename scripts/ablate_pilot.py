from dataclasses import replace
from pathlib import Path
from vlm_vad.config import load_config
from vlm_vad.pipeline import run
from vlm_vad.io import load_manifest
from vlm_vad.evaluation import evaluate_manifest

manifest = Path("data/ucf_pilot/pilot.csv")
rows = load_manifest(manifest)
base = load_config("configs/ubuntu_baseline.yaml")
for name, config in [
    ("base", base),
    ("no_context", replace(base, context_radius=0)),
    ("generic", replace(base, context_radius=0, score_prompt="generic")),
]:
    out = Path("runs/ucf6_" + name)
    if name != "base":
        run(rows, config, out, resume=True, captions_from=Path("runs/ucf6_base"))
    for raw in [True, False]:
        m = evaluate_manifest(
            manifest, out / "predictions", out / ("raw.json" if raw else "metrics.json"), raw
        )
        print(name, raw, m["roc_auc"], m["average_precision"], flush=True)
