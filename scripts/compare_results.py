"""Compare metrics only when all evaluations use the same frame label set."""

import argparse
import csv
from pathlib import Path
from vlm_vad.io import read_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics", nargs="+", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--regime", required=True, choices=["training-free", "weakly-supervised", "hybrid"]
    )
    a = p.parse_args()
    results = [read_json(path) for path in a.metrics]
    if len({r["label_set_fingerprint"] for r in results}) != 1:
        raise ValueError("Evaluation sets/labels differ; comparisons rejected")
    rows = [
        {
            "experiment": path.parent.name,
            "regime": a.regime,
            "auc": r["roc_auc"],
            "ap": r["average_precision"],
            "videos": r["videos"],
            "frames": r["frames"],
        }
        for path, r in zip(a.metrics, results)
    ]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(a.output)
