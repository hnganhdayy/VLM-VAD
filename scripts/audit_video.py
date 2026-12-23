"""Evaluate the saved classifier on additional unused test videos, without refitting."""

import csv
import json
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from training_data import ROOT, SOURCE, download, encoder
from vlm_vad.learned import CLASSES, load_encoder, cached, predict
from vlm_vad.io import file_hash, save_json


def main():
    out = Path("results/supervised")
    base = Path("data/ucf_pilot")
    with (out / "videos.csv").open() as stream:
        previous = list(csv.DictReader(stream))
    ids = {r["video"] for r in previous}
    hashes = {r["sha256"] for r in previous}
    with zipfile.ZipFile(base / "labels.zip") as z:
        test = {
            line.split()[0]
            for line in z.read(next(a for a in z.namelist() if a.endswith(".txt")))
            .decode()
            .splitlines()
            if line.strip()
        }
    catalog = json.loads((base / "catalog.json").read_text("utf8"))["siblings"]
    jobs = []
    for key, label, n in [
        ("Testing_Normal", "Normal", 20),
        ("/Fighting/", "Conflict", 1),
        ("/RoadAccidents/", "Traffic", 19),
    ]:
        selected = [
            x
            for x in catalog
            if key in x["rfilename"]
            and Path(x["rfilename"]).name in test
            and Path(x["rfilename"]).stem not in ids
        ]
        selected.sort(key=lambda v: (v["size"], v["rfilename"]))
        if len(selected) < n:
            raise ValueError(key)
        jobs.extend((x, label) for x in selected[:n])
    print("MB", sum(x["size"] for x, _ in jobs) / 1e6, flush=True)
    sha = {x["lfs"]["sha256"] for x, _ in jobs}
    if len(sha) != len(jobs) or sha & hashes:
        raise ValueError("Leakage or duplicate")
    head = Path("models/video_head.npz")
    if file_hash(head) != json.loads((out / "scores.json").read_text())["model_sha256"]:
        raise ValueError("Model changed")
    model = np.load(head, allow_pickle=False)
    encoder()
    net = load_encoder(ROOT / "clip.onnx")

    def fetch(job):
        x, label = job
        path = ROOT / "audit" / Path(x["rfilename"]).name
        digest = x["lfs"]["sha256"]
        download(path, SOURCE + x["rfilename"], digest)
        return path, label, digest

    rows = []
    with ThreadPoolExecutor(4) as pool:
        for path, label, digest in pool.map(fetch, jobs):
            probs = predict(cached(path, net, ROOT / "features", digest), model)
            rows.append([path.stem, label, CLASSES[probs.argmax()], digest, *probs])
            print(len(rows), rows[-1][:3], flush=True)
    y = [r[1] for r in rows]
    pred = [r[2] for r in rows]
    metrics = classification_report(y, pred, labels=CLASSES, output_dict=True, zero_division=0)
    metrics.update(
        classes=CLASSES,
        matrix=confusion_matrix(y, pred, labels=CLASSES).tolist(),
        model_sha256=file_hash(head),
    )
    save_json(out / "audit.json", metrics)
    with (out / "audit.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video", "reference", "prediction", "sha256", *CLASSES])
        writer.writerows(rows)
    print(metrics)


if __name__ == "__main__":
    main()
