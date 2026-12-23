"""Evaluate a frozen three-way classifier as an anomaly ranker on UCF-Crime."""

import csv
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from ucf290 import OUT, annotations, files
from vlm_vad.io import file_hash, save_json
from vlm_vad.learned import predict, CLASSES
from vlm_vad.metrics import evaluate, smooth

MODES = {
    "whole": (1, 1),
    "four": (4, 1),
    "four_smooth": (4, 3),
    "eight": (8, 1),
    "eight_smooth": (8, 3),
}
LABEL = {"Normal": 0, "Fighting": 1, "RoadAccidents": 2}


def make_labels(parts, count):
    mask = np.zeros(count, dtype=np.uint8)
    for first, last in zip(parts[1::2], parts[2::2]):
        a, b = int(first), int(last)
        if a == b == -1:
            continue
        if not (1 <= a <= b <= count + 2 and a <= count):
            raise ValueError((parts, count))
        mask[a - 1 : min(count, b)] = 1
    if bool(mask.any()) != (parts[0] != "Normal"):
        raise ValueError(parts)
    return mask


def partition(z, n, k, width, model):
    if len(z) != 16 or n < 16:
        raise ValueError("Expected 16 samples")
    # Each time bin gets the mean and population standard deviation of its images.
    groups = z.reshape(k, 16 // k, -1)
    x = np.concatenate([groups.mean(1), groups.std(1)], axis=1)
    probs = predict(x, model)
    scores = smooth(1 - probs[:, 0], width)
    return np.asarray(scores)[np.arange(n) * k // n], probs


def main():
    target = Path("results/ucf290")
    target.mkdir(exist_ok=True, parents=True)
    labels = annotations()
    source = files()
    head = Path("models/video_head.npz")
    digest = file_hash(head)
    if digest != json.loads(Path("results/supervised/audit.json").read_text())["model_sha256"]:
        raise ValueError("Frozen model required")
    model = np.load(head, allow_pickle=False)
    gt = []
    clipped = {}
    modes = {m: [] for m in MODES}
    truth, pred, table = [], [], []
    for name, parts in labels.items():
        with np.load(OUT / (name + ".npz"), allow_pickle=False) as data:
            if str(data["sha"]) != source[name]["lfs"]["sha256"]:
                raise ValueError(name)
            z, n = data["z"], int(data["n"])
        y = make_labels(parts, n)
        overflow = max(map(int, parts[1:])) - n
        if overflow > 0:
            clipped[name] = overflow
        gt.append(y)
        row = [name, parts[0], n, int(y.sum())]
        for mode, (k, width) in MODES.items():
            vector, probs = partition(z, n, k, width, model)
            modes[mode].append(vector)
            if mode == "whole":
                category = int(probs[0].argmax())
                row.extend([CLASSES[category], *probs[0]])
                if parts[0] in LABEL:
                    truth.append(LABEL[parts[0]])
                    pred.append(category)
            row.append(
                " ".join(str(float(v)) for v in vector[np.ceil(np.arange(k) * n / k).astype(int)])
            )
        table.append(row)
    y = np.concatenate(gt)
    stats = {m: evaluate(y, np.concatenate(values)) for m, values in modes.items()}
    summary = dict(
        video_count=len(labels),
        model_sha256=digest,
        frame_metrics=stats,
        clipped_end_frames=clipped,
        named_classes=CLASSES,
        classification_count=len(truth),
        confusion=confusion_matrix(truth, pred, labels=[0, 1, 2]).tolist(),
        report=classification_report(
            truth, pred, target_names=CLASSES, output_dict=True, zero_division=0
        ),
    )
    save_json(target / "evaluation.json", summary)
    with (target / "segments.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["video", "label", "frames", "positive", "prediction", *CLASSES, *MODES])
        w.writerows(table)
    print(summary)


if __name__ == "__main__":
    main()
