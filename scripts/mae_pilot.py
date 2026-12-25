"""Frozen VideoMAE, same video split and sampling positions as CLIP."""

from pathlib import Path
import json
import csv
import time
import hashlib
import resource
import torch
import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, confusion_matrix
from transformers import VideoMAEForVideoClassification

data = Path("data/learn")
out = Path("runs/mae_pilot")
out.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(6)
model = VideoMAEForVideoClassification.from_pretrained(
    ".runtime/mae_weights", local_files_only=True, use_safetensors=True
).eval()
classes = ["Normal", "Conflict", "Traffic"]
rows = list(csv.DictReader((data / "split.csv").open()))
assert len(set(r["sha256"] for r in rows)) == 60 == len(rows)
features = []
start = time.monotonic()
for i, r in enumerate(rows):
    path = data / r["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
    target = out / (r["sha256"] + ".npy")
    if not target.exists():
        c = cv2.VideoCapture(str(path))
        n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for j in range(16):
            c.set(1, int((j + 0.5) * n / 16))
            ok, frame = c.read()
            assert ok
            image = ImageOps.fit(
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                (224, 224),
                method=Image.Resampling.BICUBIC,
            )
            frames.append(np.asarray(image))
        c.release()
        x = torch.tensor(np.stack(frames), dtype=torch.float32) / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        with torch.inference_mode():
            h = model.videomae(pixel_values=x.permute(0, 3, 1, 2)[None]).last_hidden_state
            z = model.fc_norm(h.mean(1))[0]
            np.save(target, (z / z.norm()).numpy())
    features.append(np.load(target))
    print(i + 1, round(time.monotonic() - start, 2), flush=True)
X = np.stack(features).astype(float)
y = np.array([classes.index(r["label"]) for r in rows])
train = np.array([r["split"] == "train" for r in rows])
assert train.sum() == 48 and sum(r["split"] == "val" for r in rows) == 12
records = []
for C in (1, 10, 100):
    clf = LogisticRegression(C=C, max_iter=2000).fit(X[train], y[train])
    pred = clf.predict(X[~train])
    records.append(
        dict(
            C=C,
            macro_f1=f1_score(y[~train], pred, average="macro"),
            matrix=confusion_matrix(y[~train], pred).tolist(),
            correct=int((pred == y[~train]).sum()),
        )
    )
    np.savez(out / f"head_{C}.npz", weights=clf.coef_, bias=clf.intercept_, classes=classes)
result = dict(
    classes=classes,
    validation=records,
    seconds=time.monotonic() - start,
    peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    torch=torch.__version__,
)
print(result)
(out / "results.json").write_text(json.dumps(result, indent=2))
