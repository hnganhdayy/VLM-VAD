"""Frozen VideoMAE, same video split and sampling positions as CLIP."""

from pathlib import Path
import json
import csv
import time
import hashlib
import torch
import cv2
import numpy as np
from PIL import Image, ImageOps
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
data = Path("data/learn/audit")
rows = list(csv.DictReader((Path("results/supervised/audit.csv")).open()))
for r in rows:
    r["file"] = r["video"] + ".mp4"
    r["label"] = r["reference"]
    assert r["sha256"] == hashlib.sha256((data / r["file"]).read_bytes()).hexdigest()
assert len(set(r["sha256"] for r in rows)) == 40 == len(rows)
assert not set(r["sha256"] for r in rows).intersection(
    r["sha256"] for r in csv.DictReader(open("data/learn/split.csv"))
)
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

pilot = json.loads((out / "results.json").read_text())
best = max(pilot["validation"], key=lambda d: d["macro_f1"])
head = np.load(out / f"head_{best['C']}.npz")
pred = (X @ head["weights"].T + head["bias"]).argmax(axis=1)
audit = dict(
    C=best["C"],
    correct=int((pred == y).sum()),
    macro_f1=f1_score(y, pred, average="macro"),
    matrix=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    files=[(r["file"], r["label"], classes[j]) for r, j in zip(rows, pred)],
)
print(audit["matrix"])
(out / "extra.json").write_text(json.dumps(audit, indent=2))
