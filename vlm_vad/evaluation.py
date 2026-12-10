from pathlib import Path
import numpy as np
from .io import file_hash, fingerprint, load_manifest, read_json, save_json
from .metrics import evaluate, validate_vectors


def evaluate_manifest(manifest_path, prediction_dir, output, raw=False):
    rows = load_manifest(manifest_path, require_labels=True)
    prediction_dir = Path(prediction_dir)
    labels_all, scores_all, details = [], [], []
    # Fail closed: never silently drop missing videos, mismatched frames or single-class clips.
    for row in rows:
        suffix = ".raw.npy" if raw else ".npy"
        score_path = prediction_dir / (row["video_id"] + suffix)
        labels = np.load(row["label_path"], allow_pickle=False)
        scores = np.load(score_path, allow_pickle=False)
        labels, scores = validate_vectors(labels, scores)
        record = {
            "video_id": row["video_id"],
            "frames": len(labels),
            "positive_frames": int(labels.sum()),
            "label_sha256": file_hash(row["label_path"]),
            "score_sha256": file_hash(score_path),
        }
        record["per_video_metrics"] = (
            evaluate(labels, scores) if len(np.unique(labels)) == 2 else None
        )
        details.append(record)
        labels_all.append(labels)
        scores_all.append(scores)
    result = {
        **evaluate(np.concatenate(labels_all), np.concatenate(scores_all)),
        "aggregation": "global_frame_level",
        "score_type": "raw" if raw else "smoothed",
        "videos": len(rows),
        "manifest_sha256": file_hash(manifest_path),
        "evaluated_video_ids": [r["video_id"] for r in rows],
        "details": details,
        "label_set_fingerprint": fingerprint(
            [{k: d[k] for k in ("video_id", "frames", "label_sha256")} for d in details]
        ),
    }
    save_json(output, result)
    return result


def plot_prediction(path, output, labels_path=None):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError('Install plots with pip install -e ".[plot]"') from exc
    result = read_json(path)
    times = [s["start"] for s in result["segments"]] + [result["segments"][-1]["end"]]
    raw = [s["raw_score"] for s in result["segments"]]
    smooth = [s["score"] for s in result["segments"]]
    fig, ax = plt.subplots(figsize=(12, 3.5), layout="constrained")
    ax.step(times, raw + [raw[-1]], where="post", label="Raw score", alpha=0.5, color="#778899")
    ax.step(times, smooth + [smooth[-1]], where="post", label="Smoothed score", color="#16856b")
    ax.axhline(result["config"]["threshold"], linestyle="--", color="#c18435", label="Threshold")
    if labels_path:
        labels = np.load(labels_path, allow_pickle=False)
        count = result["metadata"]["frame_count"]
        validate_vectors(labels, np.zeros(count))
        ax.fill_between(
            np.arange(count) / result["metadata"]["fps"],
            0,
            1,
            where=labels.astype(bool),
            color="#d85858",
            alpha=0.15,
            label="Ground-truth anomaly",
        )
    ax.set(
        xlabel="Time (seconds)",
        ylabel="Anomaly score",
        ylim=(-0.02, 1.02),
        title=result["video_id"],
    )
    ax.legend(loc="upper right", fontsize=9)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
