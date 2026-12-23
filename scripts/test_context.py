"""Diagnostic only. Compare the longest annotated and unlabeled spans per event clip."""

from pathlib import Path
import csv
import numpy as np
from vlm_vad.learned import load_encoder, features, predict, CLASSES


def main():
    net = load_encoder("data/learn/clip.onnx")
    model = np.load("models/video_head.npz", allow_pickle=False)
    with Path("results/supervised/context.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["video", "event", "inside", "first_frame", "stop_exclusive", "prediction", "score"]
        )
        for name in ["events", "extra"]:
            root = Path("data/ucf_pilot")
            with (root / (name + ".csv")).open() as manifest:
                for row in csv.DictReader(manifest):
                    if row["event_group"] == "Normal":
                        continue
                    y = np.load(root / row["label_path"], allow_pickle=False)
                    for inside in [1, 0]:
                        edges = np.flatnonzero(np.diff(np.r_[0, (y == inside).astype(int), 0]))
                        if not len(edges):
                            continue
                        a, b = max(edges.reshape(-1, 2), key=lambda pair: pair[1] - pair[0])
                        prob = predict(
                            features(root / row["video_path"], net, (int(a), int(b))), model
                        )
                        result = [
                            row["video_id"],
                            row["event_group"],
                            inside,
                            a,
                            b,
                            CLASSES[prob.argmax()],
                            float(prob.max()),
                        ]
                        writer.writerow(result)
                        print(result, flush=True)


if __name__ == "__main__":
    main()
