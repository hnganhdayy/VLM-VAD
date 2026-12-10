import csv
import hashlib
import json
import re
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text("utf-8"))


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value):
        raise ValueError(f"Unsafe video_id: {value!r}. Use letters, digits, dot, dash, underscore.")
    return value


def load_manifest(path, require_labels=False):
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"video_id", "video_path"} <= set(reader.fieldnames or []):
            raise ValueError("Manifest needs video_id,video_path and optionally label_path,split")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    seen = set()
    for row in rows:
        safe_id(row["video_id"])
        if row["video_id"] in seen:
            raise ValueError("Duplicate video_id: " + row["video_id"])
        seen.add(row["video_id"])
        for key in ("video_path", "label_path"):
            if row.get(key):
                target = Path(row[key])
                row[key] = str((path.parent / target).resolve())
            elif key == "video_path" or require_labels:
                raise ValueError(f"Missing {key} for {row['video_id']}")
        row.setdefault("split", "unspecified")
    return rows
