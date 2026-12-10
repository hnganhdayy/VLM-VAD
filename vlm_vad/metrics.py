import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def validate_vectors(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 1 or scores.ndim != 1 or not len(labels) or labels.shape != scores.shape:
        raise ValueError("Labels/scores must be non-empty aligned 1D vectors of equal length")
    if not np.isfinite(labels).all() or not np.isfinite(scores).all():
        raise ValueError("NaN and infinity are not valid labels/scores")
    if not np.isin(labels, [0, 1]).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Labels must be binary; scores must be in [0,1]")
    return labels, scores


def evaluate(labels, scores):
    labels, scores = validate_vectors(labels, scores)
    if len(np.unique(labels)) < 2:
        raise ValueError("ROC-AUC requires both normal and anomalous frames")
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "frames": len(labels),
        "positive_frames": int(labels.sum()),
        "positive_ratio": float(labels.mean()),
    }


def smooth(scores, window):
    radius = window // 2
    return [float(np.mean(scores[max(0, i - radius) : i + radius + 1])) for i in range(len(scores))]


def frame_scores(segments, fps, count, key="score"):
    # Expand half-open segment intervals using frame index / fps, not rounded repeats.
    t = np.arange(count, dtype=np.float64) / fps
    output = np.full(count, np.nan, dtype=np.float32)
    for segment in segments:
        mask = (t >= segment["start"]) & (t < segment["end"])
        if np.isfinite(output[mask]).any():
            raise ValueError("Overlapping segment intervals")
        output[mask] = segment[key]
    if not np.isfinite(output).all():
        raise ValueError("Segment scores do not cover every video frame")
    return output


def temporal_events(segments, threshold):
    result = []
    for s in segments:
        if s["score"] < threshold:
            continue
        if result and abs(result[-1]["end"] - s["start"]) < 1e-6:
            event = result[-1]
            event["end"] = s["end"]
            if s["score"] > event["peak_score"]:
                event.update(peak_score=s["score"], category=s["category"], reason=s["reason"])
        else:
            result.append(
                {
                    "start": s["start"],
                    "end": s["end"],
                    "peak_score": s["score"],
                    "category": s["category"],
                    "reason": s["reason"],
                }
            )
    return result
