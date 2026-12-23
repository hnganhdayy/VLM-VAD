"""One frozen CLIP encoder and a trainable multinomial video classifier."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

CLASSES = ["Normal", "Conflict", "Traffic"]
VERSION = "clip-int8-center16-v1"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def load_encoder(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def features(path, encoder, span=None, return_frames=False):
    cap = cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            raise ValueError(f"Cannot decode {path}")
        first, last = span if span else (0, n)
        if not 0 <= first < last <= n:
            raise ValueError("Invalid frame interval")
        n = last - first
        frames = []
        k = min(n, 16)
        for i in range(k):
            index = first + int((i + 0.5) * n / k)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Unreadable frame {index}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image = ImageOps.fit(image, (224, 224), method=Image.Resampling.BICUBIC)
            frames.append(((np.asarray(image, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
    finally:
        cap.release()
    z = np.vstack(
        [
            encoder.run(["image_embeds"], {"pixel_values": np.stack(frames[j : j + 4])})[0]
            for j in range(0, k, 4)
        ]
    )
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
    if return_frames:
        return z, n
    return np.concatenate([z.mean(0), z.std(0)])


def predict(x, model):
    if str(model["version"]) != VERSION or model["classes"].tolist() != CLASSES:
        raise ValueError("Incompatible model")
    scores = x @ model["weights"].T + model["bias"]
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def cached(path, encoder, cache, sha):
    target = Path(cache) / VERSION / (sha + ".npy")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        value = features(path, encoder)
        with target.with_suffix(".tmp").open("wb") as f:
            np.save(f, value, allow_pickle=False)
        target.with_suffix(".tmp").replace(target)
    return np.load(target, allow_pickle=False)
