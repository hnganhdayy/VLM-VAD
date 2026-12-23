"""Direct visual classification for local offline review."""

from pathlib import Path
from PIL import Image
from .video import inspect_video, sample_segment
from .io import save_json, file_hash, fingerprint, read_json
from .pipeline import parse_score, finalize, prompt
import math


SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "minLength": 1},
        "category": {
            "type": "string",
            "enum": ["Normal", "RoadAccidents", "Fighting", "Assault", "Anomaly", "Uncertain"],
        },
        "score": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["reason", "category", "score"],
    "additionalProperties": False,
}


def classify(path, key, cfg, backend, out, layout="grid", roi=None):
    out = Path(out)
    meta = inspect_video(path)
    task = prompt(
        {"grid": "events", "sequence": "sequence", "short": "short", "motion": "events"}[layout]
    )
    signature = {
        "sha256": file_hash(path),
        "model": backend.identity("vision"),
        "config": cfg.to_dict(),
        "task": task,
        "layout": "3x3-v1" if layout == "grid" else f"{layout}-v1",
        "schema": SCHEMA,
    }
    if layout == "motion" and roi is not None:
        raise ValueError("Automatic motion selection cannot use a manual ROI")
    if roi is not None:
        signature["roi"] = list(roi)
    cache = out / "observations" / (key + ".json")
    record = read_json(cache) if cache.exists() else {"signature": signature, "segments": []}
    if fingerprint(record["signature"]) != fingerprint(signature):
        raise ValueError("Input or settings changed. Choose another output folder.")
    segs = record["segments"]
    total = math.ceil(meta["duration"] / cfg.segment_seconds)
    for i in range(len(segs), total):
        start = i * cfg.segment_seconds
        end = min(start + cfg.segment_seconds, meta["duration"])
        frames, indices, times = sample_segment(
            path, start, end, cfg.frames_per_segment, cfg.image_size, roi
        )
        region = roi
        if layout == "motion":
            region = motion_box(frames)
            if region:
                frames, indices, times = sample_segment(
                    path, start, end, cfg.frames_per_segment, cfg.image_size, region
                )
        images = frames
        hint = ""
        if layout in {"grid", "short", "motion"}:
            side = 2 if layout == "short" else 3
            w, h = frames[0].size
            sheet = Image.new("RGB", (side * w, side * h))
            for j, im in enumerate(frames):
                sheet.paste(im, ((j % side) * w, (j // side) * h))
            images = [sheet]
            hint = f" There are {len(frames)} valid panels. Ignore trailing black padding."
        print(key, i + 1, total, flush=True)
        for attempt in range(3):
            try:
                answer = backend.generate(
                    "vision",
                    task
                    + hint
                    + (
                        " A previous response was invalid. Score the INCIDENT, not certainty. For normal motion return a low score near zero."
                        if attempt == 1
                        else " Describe only the clearest visible motion. Use 0.1 for ordinary activity without incident."
                        if attempt
                        else ""
                    ),
                    images=images,
                    structured=SCHEMA,
                )
                s = parse_score(answer["text"])
                if s["category"] not in {
                    "Fighting",
                    "Assault",
                    "RoadAccidents",
                    "Normal",
                    "Uncertain",
                    "Anomaly",
                }:
                    raise ValueError("Unknown event")
                break
            except (ValueError, TypeError):
                if attempt == 2:
                    raise
        segs.append(
            dict(
                index=i,
                region=region,
                start=start,
                end=end,
                frame_indices=indices,
                frame_times=times,
                caption=s["reason"],
                generation=answer,
                **s,
            )
        )
        save_json(cache, record)
    result = finalize(
        {"video_id": key, "metadata": meta, "segments": segs, "fingerprint": fingerprint(record)},
        cfg,
        out,
    )

    result["roi"] = roi
    result["method"] = f"direct-{layout}-v1"
    result["events"] = event_intervals(result["segments"], cfg.threshold)
    save_json(out / "predictions" / (key + ".json"), result)
    return result


def event_intervals(segments, threshold):
    from .metrics import temporal_events
    from itertools import groupby

    return [
        event
        for _, chunk in groupby(segments, key=lambda s: group(s["category"]))
        for event in temporal_events(list(chunk), threshold)
    ]


def group(cat):
    return {
        "Assault": "Conflict",
        "Fighting": "Conflict",
        "RoadAccidents": "Traffic",
        "Anomaly": "Other",
    }.get(cat, cat)


def motion_box(frames):
    import cv2
    import numpy as np

    if len(frames) < 2:
        return None
    gray = [cv2.GaussianBlur(np.asarray(f.convert("L")), (5, 5), 0) for f in frames]
    change = np.abs(np.diff(np.stack(gray).astype(np.int16), axis=0))
    # Find the window with the largest change between two consecutive samples.
    h, w = gray[0].shape
    rh, rw = max(1, round(h * 0.4)), max(1, round(w * 0.62))
    best = 0
    box = None
    for diff in change:
        mask = (diff > 32).astype("uint8")
        if mask.mean() > 0.45:
            continue
        t = cv2.integral(mask)
        sums = t[rh:, rw:] - t[:-rh, rw:] - t[rh:, :-rw] + t[:-rh, :-rw]
        y, x = map(int, np.unravel_index(sums.argmax(), sums.shape))
        n = int(sums[y, x])
        if n > best and n > 0.04 * rw * rh:
            best = n
            box = [x / w, y / h, (x + rw) / w, (y + rh) / h]
    return box
