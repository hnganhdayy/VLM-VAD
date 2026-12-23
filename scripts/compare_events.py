"""Check a paired experiment and publish aggregate and per-video decisions only."""

import argparse
import csv
from pathlib import Path
from collections import Counter
from vlm_vad.io import read_json, save_json


def compare(root, output):
    rows = []
    seen = set()
    stats = {}
    for split, pair in [("A", ["check_grid", "motion_a"]), ("B", ["grid_b", "motion_b"])]:
        reference = None
        for folder in pair:
            run = root / folder
            summary = read_json(run / "summary.json")
            metrics = read_json(run / "metrics.json")
            ids = [v["video"] for v in summary["videos"]]
            assert_same = (metrics["label_set_fingerprint"], ids)
            if reference is None:
                reference = assert_same
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError("Duplicate video across groups")
                seen.update(ids)
            if reference != assert_same or ids != metrics["evaluated_video_ids"]:
                raise ValueError("Different labels or videos")
            counts = Counter()
            correct = Counter()
            for v in summary["videos"]:
                ref = v["reference"]
                counts[ref] += 1
                correct[ref] += int(v["matched"])
                rows.append(
                    [
                        split,
                        summary["method"],
                        v["video"],
                        ref,
                        v["prediction"],
                        v["peak"],
                        v["start"],
                        v["end"],
                        int(v["matched"]),
                    ]
                )
            stats[folder] = dict(
                frames=metrics["frames"],
                positives=metrics["positive_frames"],
                roc_auc=metrics["roc_auc"],
                ap=metrics["average_precision"],
                total=dict(counts),
                matched=dict(correct),
            )
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "comparison.json", stats)
    with (output / "decisions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "sample",
                "method",
                "video",
                "reference",
                "prediction",
                "peak",
                "peak_start",
                "peak_end",
                "matched",
            ]
        )
        writer.writerows(rows)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results/paired"))
    args = parser.parse_args()
    print(compare(args.root, args.output))
