"""Aggregate only complete predictions against the same pilot labels."""

from pathlib import Path
import csv
import numpy as np
from vlm_vad.io import load_manifest, read_json, file_hash
from vlm_vad.metrics import evaluate, validate_vectors


def summarize(folder, manifest):
    state = read_json(folder / "run.json")
    if state["status"] != "completed":
        raise ValueError(f"Incomplete run: {folder}")
    rows = load_manifest(manifest, require_labels=True)
    if [r["video_id"] for r in rows] != [r["video_id"] for r in state["manifest"]]:
        raise ValueError("Mismatched video list")
    labels = []
    raw = []
    scores = []
    detail = []
    for row in rows:
        key = row["video_id"]
        if read_json(folder / "captions" / f"{key}.json")["signature"]["video_sha256"] != file_hash(
            row["video_path"]
        ):
            raise ValueError(key)
        y = np.load(row["label_path"], allow_pickle=False)
        pred = folder / "predictions"
        s = np.load(pred / f"{key}.npy", allow_pickle=False)
        v = np.load(pred / f"{key}.raw.npy", allow_pickle=False)
        validate_vectors(y, s)
        validate_vectors(y, v)
        labels.append(y)
        raw.append(v)
        scores.append(s)
        data = read_json(pred / f"{key}.json")
        detail.append(
            [
                folder.name,
                key,
                len(y),
                int(y.sum()),
                round(float(s.max()), 4),
                len(data["events"]),
                ",".join(x["category"] for x in data["segments"]),
            ]
        )
    y = np.concatenate(labels)
    results = []
    for kind, vectors in [("raw", raw), ("smooth", scores)]:
        v = np.concatenate(vectors)
        m = evaluate(y, v)
        threshold = state["config"]["threshold"]
        alert = v >= threshold
        results.append(
            [
                folder.name,
                kind,
                len(y),
                int(y.sum()),
                round(m["roc_auc"], 6),
                round(m["average_precision"], 6),
                threshold,
                int(y[alert].sum()),
                int(alert.sum() - y[alert].sum()),
                sum(t["wall_seconds"] for t in state["attempts"]),
            ]
        )
    return results, detail


if __name__ == "__main__":
    import sys

    folders = [Path(x) for x in sys.argv[1:]]
    if not folders:
        raise SystemExit("Supply run folders")
    out = Path("runs/pilot_summary")
    out.mkdir(exist_ok=True, parents=True)
    with (
        (out / "metrics.csv").open("w", newline="") as f,
        (out / "videos.csv").open("w", newline="") as g,
    ):
        m = csv.writer(f)
        v = csv.writer(g)
        m.writerow(
            "run,score_type,frames,positive_frames,roc_auc,ap,threshold,true_positive_frames,false_positive_frames,seconds_including_retries".split(
                ","
            )
        )
        v.writerow("run,video,frames,positive_frames,peak,alerts,segment_categories".split(","))
        for folder in folders:
            results, details = summarize(folder, Path("data/ucf_pilot/pilot.csv"))
            m.writerows(results)
            v.writerows(details)
