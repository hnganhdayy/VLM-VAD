"""Resumable A0-A4 evaluation with the original 8s protocol. Run on Linux."""

import csv
import fcntl
import time
import traceback
from datetime import datetime
from dataclasses import replace
from pathlib import Path
import numpy as np
from ucf290 import BASE, ROOT, OUT, annotations, files
from report290 import make_labels
from vlm_vad.pipeline import caption_video, score_video, finalize, CLASSES, parse_score
from vlm_vad.io import file_hash, save_json, read_json, load_manifest
from vlm_vad.backends import make_backend
from vlm_vad.config import load_config
from vlm_vad.evaluation import evaluate_manifest

RUN = Path("runs/qwen290")
MAN = RUN / "manifest.csv"
KEYS = ["a0_generic", "a1_taxonomy", "a2_context", "a3_smoothing", "a4_more_frames"]


def prepare():
    items = files()
    rows = []
    for name, parts in annotations().items():
        src = next(p for p in [BASE / name, ROOT / "audit" / name, OUT / name] if p.is_file())
        with np.load(OUT / (name + ".npz"), allow_pickle=False) as data:
            n = int(data["n"])
            if str(data["sha"]) != items[name]["lfs"]["sha256"]:
                raise ValueError(name)
        label = RUN / "labels" / (src.stem + ".npy")
        label.parent.mkdir(exist_ok=True)
        np.save(label, make_labels(parts, n))
        rows.append((n, src.stem, src.resolve(), label.resolve()))
    with MAN.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "video_path", "label_path"])
        w.writerows(r[1:] for r in sorted(rows))
    return load_manifest(MAN, True), items


class Retry:
    def __init__(self, backend):
        self.backend = backend
        self.identity = backend.identity

    def generate(self, kind, prompt, **kwargs):
        for retry in range(5):
            try:
                if retry >= 2 and kind == "text":
                    kwargs["structured"] = {
                        "type": "object",
                        "properties": {
                            "reason": {"type": "string", "minLength": 1},
                            "category": {"type": "string", "enum": sorted(CLASSES)},
                            "score": {"type": "number", "minimum": 0, "maximum": 1},
                        },
                        "required": ["reason", "category", "score"],
                    }
                    prompt = (
                        prompt.split("\nRetry constraint")[0]
                        + "\nRetry constraint: Normal activity has low severity (0.1); only output valid JSON."
                    )
                images = kwargs.get("images")
                suffix = ""
                if images and retry:
                    from PIL import Image

                    cols = 2 if retry % 2 else 4
                    w, h = images[0].size
                    grid = Image.new("RGB", (cols * w, ((len(images) + cols - 1) // cols) * h))
                    for i, im in enumerate(images):
                        grid.paste(im, (i % cols * w, i // cols * h))
                    if retry >= 3:
                        grid.thumbnail((512, 512))
                    kwargs = dict(kwargs, images=[grid])
                    suffix = f" Frames are arranged in {cols} columns in time order, left to right then top to bottom."
                ans = self.backend.generate(kind, prompt + suffix, **kwargs)
                if kind == "vision" and len(set(ans["text"].strip())) < 6:
                    raise ValueError("Degenerate caption")
                if suffix:
                    ans["retry_grid_size"] = list(grid.size)
                    ans["retry_frame_grid"] = cols
                    ans["retry_prompt_suffix"] = suffix
                if kind == "text":
                    try:
                        parse_score(ans["text"])
                    except (ValueError, TypeError):
                        if "Return valid JSON only:" not in prompt:
                            return ans
                        raise
                if retry:
                    ans["retry"] = retry
                return ans
            except Exception as e:
                if retry == 4:
                    raise
                print("retry", retry, type(e).__name__, flush=True)
                time.sleep(2**retry)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows, items = prepare()
    base = load_config("configs/ablation_3b.yaml")
    cfg = [
        replace(base, score_prompt="generic", context_radius=0, smoothing_window=1),
        replace(base, context_radius=0, smoothing_window=1),
        replace(base, smoothing_window=1),
        base,
        replace(base, frames_per_segment=8),
    ]
    backend = Retry(make_backend(base))
    totals = [0] * 5

    def status(stage, video=None):
        save_json(
            RUN / "progress.json",
            dict(
                updated=datetime.now().isoformat(),
                stage=stage,
                video=video,
                counts=dict(zip(KEYS, totals)),
                expected=len(rows),
            ),
        )

    status("start")
    # Bound the time between complete paired comparisons. No label enters a prompt.
    for start in range(0, len(rows), 10):
        batch = rows[start : start + 10]
        for r in batch:
            name = Path(r["video_path"]).name
            if file_hash(r["video_path"]) != items[name]["lfs"]["sha256"]:
                raise ValueError(name)
        for k in [0, 4]:
            for r in batch:
                status("caption" + str(k), r["video_id"])
                caption_video(r, cfg[k], backend, RUN / KEYS[k], True)
        for k in range(5):
            folder = RUN / KEYS[k]
            for r in batch:
                vid = r["video_id"]
                status(KEYS[k], vid)
                if k in (1, 2, 3):
                    caps = caption_video(r, cfg[k], backend, folder, True, RUN / KEYS[0])
                else:
                    caps = read_json(folder / "captions" / (vid + ".json"))
                if k == 3:
                    # A2 and A3 share identical raw predictions. Only the smoothing differs.
                    scores = read_json(RUN / KEYS[2] / "scores" / (vid + ".json"))
                    if not scores["complete"]:
                        raise ValueError(vid)
                else:
                    scores = score_video(caps, cfg[k], backend, folder, True)
                pred = finalize(scores, cfg[k], folder)
                if pred["metadata"]["frame_count"] != len(np.load(r["label_path"])):
                    raise ValueError(vid)
                totals[k] += 1
        status("batch complete")
    if totals != [290] * 5:
        raise ValueError(totals)
    result = {}
    for key in KEYS:
        m = evaluate_manifest(MAN, RUN / key / "predictions", RUN / key / "metrics.json")
        result[key] = {
            k: m[k]
            for k in [
                "videos",
                "frames",
                "positive_frames",
                "roc_auc",
                "average_precision",
                "label_set_fingerprint",
            ]
        }
        if (m["videos"], m["frames"], m["positive_frames"]) != (290, 1111808, 84338):
            raise ValueError(key)
    if len({v["label_set_fingerprint"] for v in result.values()}) != 1:
        raise ValueError("Different labels")
    save_json(RUN / "results.json", result)
    status("completed")
    backend.backend.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
