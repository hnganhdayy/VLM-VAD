import csv
import json
import math
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from . import __version__
from .backends import make_backend
from .io import file_hash, fingerprint, read_json, save_json
from .metrics import frame_scores, smooth, temporal_events
from .video import inspect_video, sample_segment

CLASSES = {
    "Normal",
    "Uncertain",
    "Anomaly",
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "RoadAccidents",
    "Robbery",
    "Shooting",
    "Shoplifting",
    "Stealing",
    "Vandalism",
}


def parse_score(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    score = value.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        raise ValueError("Expected a finite anomaly score in [0,1]")
    if (
        value.get("category") not in CLASSES
        or not isinstance(value.get("reason"), str)
        or not value["reason"].strip()
    ):
        raise ValueError("Invalid category/reason")
    if value["category"] == "Normal" and score >= 0.5:
        raise ValueError("Normal requires a low anomaly score, not high classification confidence")
    return {"raw_score": float(score), "category": value["category"], "reason": value["reason"]}


def prompt(name):
    return (Path(__file__).parent / "prompts" / f"{name}.txt").read_text("utf-8")


def provenance():
    result = {
        "package_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    root = Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        result["git_commit"] = None
        return result
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        result["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        result["git_commit"] = None
    return result


def cached_or_new(path, key, initial, resume):
    if path.exists():
        if not resume:
            raise ValueError(f"Output exists: {path}. Use --resume or choose a new run directory.")
        value = read_json(path)
        if value.get("fingerprint") != key:
            raise ValueError(f"Incompatible cached artifact: {path}. Use a new run directory.")
        return value
    return {**initial, "fingerprint": key}


def caption_video(row, config, backend, output, resume, captions_from=None):
    video_id = row["video_id"]
    source_hash = file_hash(row["video_path"])
    text_prompt = prompt(config.caption_prompt)
    signature = {
        "video_sha256": source_hash,
        "model": backend.identity("vision"),
        "prompt": text_prompt,
        "sampling": {
            k: getattr(config, k) for k in ("segment_seconds", "frames_per_segment", "image_size")
        },
        "seed": config.seed,
        "max_new_tokens": config.max_new_tokens,
        "num_ctx": config.num_ctx,
    }
    key = fingerprint(signature)
    path = output / "captions" / f"{video_id}.json"
    if captions_from:
        external = read_json(Path(captions_from) / "captions" / f"{video_id}.json")
        if external.get("fingerprint") != key or not external.get("complete"):
            raise ValueError(
                f"Caption reuse rejected for {video_id}: model, prompt, sampling or source changed"
            )
        if path.exists() and read_json(path).get("fingerprint") != key:
            raise ValueError("Refusing to replace incompatible captions")
        save_json(path, external)
        print(f"[{video_id}] reused complete captions", flush=True)
        return external
    metadata = inspect_video(row["video_path"])
    artifact = cached_or_new(
        path,
        key,
        {
            "video_id": video_id,
            "metadata": metadata,
            "signature": signature,
            "segments": [],
            "complete": False,
        },
        resume,
    )
    count = math.ceil(metadata["duration"] / config.segment_seconds)
    for i in range(len(artifact["segments"]), count):
        start, end = (
            i * config.segment_seconds,
            min((i + 1) * config.segment_seconds, metadata["duration"]),
        )
        print(f"[{video_id}] caption {i + 1}/{count}", flush=True)
        images, indices, times = sample_segment(
            row["video_path"], start, end, config.frames_per_segment, config.image_size
        )
        answer = backend.generate(
            "vision",
            text_prompt + "\nFrame timestamps (seconds): " + json.dumps(times),
            images=images,
        )
        artifact["segments"].append(
            {
                "index": i,
                "start": start,
                "end": end,
                "frame_indices": indices,
                "frame_times": times,
                "caption": answer["text"],
                "generation": answer,
            }
        )
        save_json(path, artifact)
    artifact["complete"] = True
    save_json(path, artifact)
    return artifact


def score_video(captions, config, backend, output, resume, video_path=None):
    video_id = captions["video_id"]
    if not captions.get("complete"):
        raise ValueError(f"Incomplete captions for {video_id}")
    text_prompt = prompt(config.score_prompt)
    if config.visual_review:
        text_prompt += "\n" + prompt("review")
        if not video_path or file_hash(video_path) != captions["signature"]["video_sha256"]:
            raise ValueError("Source changed before visual review")
    signature = {
        "captions": fingerprint(captions),
        "model": backend.identity("text"),
        "prompt": text_prompt,
        "context_radius": config.context_radius,
        "seed": config.seed,
        "max_new_tokens": config.max_new_tokens,
        "num_ctx": config.num_ctx,
    }
    path = output / "scores" / f"{video_id}.json"
    artifact = cached_or_new(
        path,
        fingerprint(signature),
        {
            "video_id": video_id,
            "metadata": captions["metadata"],
            "signature": signature,
            "segments": [],
            "complete": False,
        },
        resume,
    )
    segments = captions["segments"]
    for i in range(len(artifact["segments"]), len(segments)):
        print(f"[{video_id}] score {i + 1}/{len(segments)}", flush=True)
        r = config.context_radius
        context = [
            {
                "target": j == i,
                "start": segments[j]["start"],
                "end": segments[j]["end"],
                "description": segments[j]["caption"],
            }
            for j in range(max(0, i - r), min(len(segments), i + r + 1))
        ]
        query = text_prompt + "\nOBSERVATIONS_JSON:\n" + json.dumps(context, ensure_ascii=False)
        images = None
        if config.visual_review:
            target = segments[i]
            images, indices, _ = sample_segment(
                video_path,
                target["start"],
                target["end"],
                config.frames_per_segment,
                config.image_size,
            )
            if indices != target["frame_indices"]:
                raise ValueError("Visual review sampling differs from captions")
        attempts = []
        for attempt in range(2):
            answer = backend.generate(
                "text",
                query
                + (
                    "\nReturn valid JSON only: score, category, reason. Score is anomaly severity: Normal must be below 0.5; zero means no anomaly, one means strong anomaly, NOT classification confidence."
                    if attempt
                    else ""
                ),
                structured=True,
                images=images,
            )
            attempts.append(answer)
            try:
                parsed = parse_score(answer["text"])
                break
            except (ValueError, TypeError):
                if attempt:
                    save_json(
                        output / "errors" / f"{video_id}-{i}.json",
                        {"attempts": attempts, "prompt": query},
                    )
                    raise ValueError(
                        f"Invalid score for {video_id} segment {i}; responses saved under errors/"
                    )
        artifact["segments"].append({**segments[i], **parsed, "score_attempts": attempts})
        save_json(path, artifact)
    artifact["complete"] = True
    save_json(path, artifact)
    return artifact


def finalize(scores, config, output):
    video_id = scores["video_id"]
    segments = [dict(s) for s in scores["segments"]]
    for segment, value in zip(
        segments, smooth([s["raw_score"] for s in segments], config.smoothing_window)
    ):
        segment["score"] = value
    result = {
        "video_id": video_id,
        "complete": True,
        "metadata": scores["metadata"],
        "config": config.to_dict(),
        "scores_fingerprint": scores["fingerprint"],
        "segments": segments,
        "events": temporal_events(segments, config.threshold),
        "evaluation_protocol": "offline",
    }
    folder = output / "predictions"
    folder.mkdir(parents=True, exist_ok=True)
    save_json(folder / f"{video_id}.json", result)
    meta = result["metadata"]
    for key, suffix in (("score", ""), ("raw_score", ".raw")):
        vector = frame_scores(segments, meta["fps"], meta["frame_count"], key)
        target = folder / f"{video_id}{suffix}.npy"
        with target.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, vector, allow_pickle=False)
        target.with_suffix(".tmp").replace(target)
    with (folder / f"{video_id}.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = ["index", "start", "end", "raw_score", "score", "category", "reason", "caption"]
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(segments)
    return result


def run(rows, config, output, resume=False, stage="all", captions_from=None, backend=None):
    config.validate()
    if stage not in ("all", "caption", "score") or not rows:
        raise ValueError("A non-empty manifest and valid stage are required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".running.lock"
    try:
        handle = lock.open("x")
    except FileExistsError as exc:
        raise ValueError(
            f"Run is locked: {output}. If a process crashed, verify it stopped before removing .running.lock."
        ) from exc
    handle.close()
    started = time.monotonic()
    owned_backend = backend is None
    state = None
    try:
        key = fingerprint({"rows": rows, "config": config.to_dict()})
        state = cached_or_new(
            output / "run.json",
            key,
            {
                "config": config.to_dict(),
                "manifest": rows,
                "provenance": provenance(),
                "attempts": [],
            },
            resume,
        )
        state.update(status="running", stage=stage)
        state.pop("error", None)
        state["attempts"].append(
            {"started_at": datetime.now(timezone.utc).isoformat(), "stage": stage}
        )
        save_json(output / "run.json", state)
        backend = backend or make_backend(config)
        state["models"] = {kind: backend.identity(kind) for kind in ("vision", "text")}
        save_json(output / "run.json", state)
        if stage in ("all", "caption"):
            for row in rows:
                caption_video(row, config, backend, output, resume, captions_from)
            backend.release()
        if stage in ("all", "score"):
            for row in rows:
                captions = read_json(output / "captions" / f"{row['video_id']}.json")
                if stage == "score":
                    signature = captions.get("signature", {})
                    if signature.get("video_sha256") != file_hash(row["video_path"]):
                        raise ValueError("Source video changed since captioning; use a new run")
                    if signature.get("model") != backend.identity("vision") or signature.get(
                        "prompt"
                    ) != prompt(config.caption_prompt):
                        raise ValueError("Caption model or prompt changed; use a new run")
                scores = score_video(captions, config, backend, output, resume, row["video_path"])
                finalize(scores, config, output)
        state.update(status="completed" if stage != "caption" else "captioned")
    except BaseException as exc:
        if state is not None:
            state.update(
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        raise
    finally:
        try:
            if state is not None:
                state["attempts"][-1]["wall_seconds"] = round(time.monotonic() - started, 3)
                save_json(output / "run.json", state)
        finally:
            try:
                if backend and owned_backend:
                    backend.close()
            finally:
                lock.unlink(missing_ok=True)
    return state
