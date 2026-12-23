from pathlib import Path
from vlm_vad.evaluation import evaluate_manifest
from vlm_vad.io import save_json, read_json
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("runs/ablation_report"))
    p.add_argument("--manifest", type=Path, default=Path("data/ucf_pilot/pilot.csv"))
    a = p.parse_args()
    results = {}
    for key in read_json(a.output / "plan.json")["variants"]:
        folder = a.output / key
        if read_json(folder / "run.json")["status"] != "completed":
            raise ValueError(key)
        m = evaluate_manifest(a.manifest, folder / "predictions", folder / "metrics.json")
        results[key] = {
            field: m[field]
            for field in [
                "roc_auc",
                "average_precision",
                "frames",
                "positive_frames",
                "videos",
                "label_set_fingerprint",
            ]
        }
    if len({v["label_set_fingerprint"] for v in results.values()}) != 1:
        raise ValueError("Mismatched labels")
    save_json(Path("results/ablation/qwen.json"), results)
    print(results)


if __name__ == "__main__":
    main()
