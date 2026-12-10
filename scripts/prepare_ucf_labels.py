"""Convert official-style UCF annotation rows to per-frame .npy labels.

Expected row: video_filename category start end [start end ...].
Index convention MUST be specified explicitly. Does not download data.
"""

import argparse
import csv
import os
from pathlib import Path
import numpy as np
from vlm_vad.io import load_manifest
from vlm_vad.video import inspect_video


def intervals_to_labels(tokens, count, indexing):
    if len(tokens) % 2:
        raise ValueError("Unpaired start/end frame")
    labels = np.zeros(count, dtype=np.uint8)
    for raw_start, raw_end in zip(tokens[::2], tokens[1::2]):
        start, end = int(raw_start), int(raw_end)
        if (start, end) == (-1, -1):
            continue
        if indexing == "one-based-inclusive":
            start -= 1
        elif indexing == "zero-based-inclusive":
            end += 1
        if not 0 <= start < end <= count:
            raise ValueError(
                f"Invalid interval {raw_start}:{raw_end} for {count} frames; check annotation convention"
            )
        labels[start:end] = 1
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--annotations", required=True, type=Path)
    p.add_argument(
        "--indexing",
        required=True,
        choices=["one-based-inclusive", "zero-based-inclusive", "zero-based-half-open"],
    )
    p.add_argument("--labels-dir", required=True, type=Path)
    p.add_argument("--output-manifest", required=True, type=Path)
    a = p.parse_args()
    rows = load_manifest(a.manifest)
    annotations = {}
    for line in a.annotations.read_text("utf-8-sig").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"Unexpected annotation row: {line}")
        name = Path(fields[0]).stem
        if name in annotations:
            raise ValueError(f"Duplicate annotation: {name}")
        annotations[name] = fields[2:]
    a.labels_dir.mkdir(parents=True, exist_ok=True)
    output = []
    for row in rows:
        key = Path(row["video_path"]).stem
        if key not in annotations:
            raise ValueError(
                f"Missing annotation for {key}; normal videos must also be listed explicitly"
            )
        metadata = inspect_video(row["video_path"])
        labels = intervals_to_labels(annotations[key], metadata["frame_count"], a.indexing)
        target = a.labels_dir / (row["video_id"] + ".npy")
        with target.open("xb") as stream:
            np.save(stream, labels, allow_pickle=False)
        output.append(
            {
                "video_id": row["video_id"],
                "video_path": os.path.relpath(
                    row["video_path"], a.output_manifest.parent.resolve()
                ),
                "label_path": os.path.relpath(target.resolve(), a.output_manifest.parent.resolve()),
                "split": row.get("split", "test"),
            }
        )
    a.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with a.output_manifest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["video_id", "video_path", "label_path", "split"]
        )
        writer.writeheader()
        writer.writerows(output)
    print(
        f"Wrote {len(output)} label vectors. Verify boundaries against the dataset's evaluation code before reporting results."
    )


if __name__ == "__main__":
    main()
