"""Train on official training videos. Select C on validation only."""

import csv
import time
from pathlib import Path
import numpy as np
from inspect import signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
from vlm_vad.learned import CLASSES, VERSION, cached, load_encoder, predict
from vlm_vad.io import file_hash, save_json
from training_data import ROOT, encoder


def main():
    started = time.monotonic()
    encoder()
    net = load_encoder(ROOT / "clip.onnx")
    rows = []
    with (ROOT / "split.csv").open() as f:
        for row in csv.DictReader(f):
            rows.append((ROOT / row["file"], row["label"], row["split"], row["sha256"]))
    for manifest in ["events", "extra"]:
        p = Path("data/ucf_pilot") / (manifest + ".csv")
        with p.open() as f:
            for row in csv.DictReader(f):
                path = p.parent / row["video_path"]
                rows.append((path, row["event_group"], "test", file_hash(path)))
    if len(set(r[3] for r in rows)) != len(rows) or len({r[0].stem for r in rows}) != len(rows):
        raise ValueError("Duplicate video across splits")
    y = np.array([CLASSES.index(r[1]) for r in rows])
    splits = np.array([r[2] for r in rows])
    tr, val, test = [splits == k for k in ["train", "val", "test"]]
    x = []
    for i, (path, _, _, sha) in enumerate(rows):
        if sha != file_hash(path):
            raise ValueError(path)
        x.append(cached(path, net, ROOT / "features", sha))
        print(i + 1, path.name, flush=True)
    x = np.asarray(x, np.float64)
    trials = []
    for c in (1, 10, 100):
        params = (
            {"alpha": 1 / c} if "alpha" in signature(LogisticRegression).parameters else {"C": c}
        )
        clf = LogisticRegression(**params, max_iter=2000, tol=1e-7).fit(x[tr], y[tr])
        trials.append((float(f1_score(y[val], clf.predict(x[val]), average="macro")), c, clf))
    _, c, clf = max(trials, key=lambda t: t[0])
    model = Path("models/video_head.npz")
    model.parent.mkdir(exist_ok=True)
    np.savez(model, weights=clf.coef_, bias=clf.intercept_, classes=CLASSES, version=VERSION)
    probs = predict(x[test], np.load(model, allow_pickle=False))
    np.testing.assert_allclose(probs, clf.predict_proba(x[test]), atol=1e-8)
    pred = probs.argmax(1)
    counts = {k: int((splits == k).sum()) for k in set(splits.tolist())}
    info = dict(
        classes=CLASSES,
        counts=counts,
        version=VERSION,
        validation_macro_f1={str(v): s for s, v, _ in trials},
        C=c,
        model_sha256=file_hash(model),
        correct=int((y[test] == pred).sum()),
        accuracy=float(accuracy_score(y[test], pred)),
        matrix=confusion_matrix(y[test], pred, labels=[0, 1, 2]).tolist(),
        details=classification_report(
            y[test], pred, target_names=CLASSES, output_dict=True, zero_division=0
        ),
        seconds=time.monotonic() - started,
    )
    out = Path("results/supervised")
    out.mkdir(exist_ok=True, parents=True)
    save_json(out / "scores.json", info)
    with (out / "videos.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "split", "reference", "sha256", "prediction", *CLASSES])
        for (path, label, split, sha), prob in zip(
            rows, predict(x, np.load(model, allow_pickle=False))
        ):
            w.writerow([path.stem, split, label, sha, CLASSES[prob.argmax()], *prob])
    print(info)


if __name__ == "__main__":
    main()
