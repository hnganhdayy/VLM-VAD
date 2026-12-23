"""Cache 16 normalized CLIP vectors per video for the official 290-video list."""

import csv
import json
import zipfile
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import httpx
from training_data import SOURCE, ROOT, encoder
from vlm_vad.learned import features, load_encoder

BASE = Path("data/ucf_pilot")
OUT = Path("data/ucf290")


def annotations():
    with zipfile.ZipFile(BASE / "labels.zip") as z:
        lines = z.read(next(f for f in z.namelist() if f.endswith(".txt"))).decode().splitlines()
    result = {line.split()[0]: line.split()[1:] for line in lines if line.strip()}
    if len(result) != 290:
        raise ValueError("Wrong test set")
    return result


def files():
    labels = annotations()
    rows = json.loads((BASE / "catalog.json").read_text("utf8"))["siblings"]
    items = {
        Path(x["rfilename"]).name: x
        for x in rows
        if x["rfilename"].startswith(("Anomaly-Videos-Part", "Testing_Normal_Videos_Anomaly/"))
        and Path(x["rfilename"]).name in labels
    }
    if set(items) != set(labels):
        raise ValueError("Missing source files")
    with (ROOT / "split.csv").open() as f:
        train = {r["sha256"] for r in csv.DictReader(f)}
    if train & {v["lfs"]["sha256"] for v in items.values()}:
        raise ValueError("Train overlap")
    return items


def download(name, x):
    sha = x["lfs"]["sha256"]
    dest = OUT / name
    for path in [BASE / name, ROOT / "audit" / name, dest]:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            return path
    for attempt in range(4):
        try:
            url = SOURCE + x["rfilename"] + ("?download=true" if attempt % 2 else "")
            with httpx.stream("GET", url, follow_redirects=True, timeout=100) as r:
                r.raise_for_status()
                digest = hashlib.sha256()
                with dest.with_suffix(".part").open("wb") as f:
                    for buf in r.iter_bytes():
                        digest.update(buf)
                        f.write(buf)
            if digest.hexdigest() != sha:
                raise ValueError("Bad hash")
            dest.with_suffix(".part").replace(dest)
            return dest
        except Exception as e:
            print(name, type(e).__name__, str(e)[:55], flush=True)
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    items = files()
    encoder()
    net = load_encoder(ROOT / "clip.onnx")
    failed = []
    with ThreadPoolExecutor(6) as pool:
        futures = {
            pool.submit(download, n, x): n
            for n, x in items.items()
            if not (OUT / (n + ".npz")).exists()
        }
        for i, f in enumerate(as_completed(futures)):
            name = futures[f]
            try:
                path = f.result()
                z, n = features(path, net, return_frames=True)
                with (OUT / (name + ".tmp")).open("wb") as stream:
                    np.savez(stream, z=z, n=n, sha=items[name]["lfs"]["sha256"])
                (OUT / (name + ".tmp")).replace(OUT / (name + ".npz"))
                if i % 10 == 0:
                    print(i + 1, len(futures), name, flush=True)
            except Exception as e:
                print(name, str(e)[:80], flush=True)
                failed.append(name)
    if failed:
        raise ValueError(failed)


if __name__ == "__main__":
    main()
