"""Prepare a small supervised split without using test labels for fitting."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import httpx

SOURCE = "https://huggingface.co/datasets/AllenXeon/ucf_crime/resolve/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d/"
ROOT = Path("data/learn")


def download(path, url, sha):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        r = httpx.get(url, follow_redirects=True, timeout=120)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != sha:
            raise ValueError(path)
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(path)


def encoder():
    download(
        ROOT / "clip.onnx",
        "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx",
        "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    )


def main():
    download(
        ROOT / "train.txt",
        SOURCE + "UCF_Crimes-Train-Test-Split/Anomaly_Detection_splits/Anomaly_Train.txt",
        "ea91e03de7581bfa6b139e663ebb7511ab1651c33427f85741d3f497a2027744",
    )
    train = {Path(f.strip()).name for f in (ROOT / "train.txt").read_text().splitlines()}
    files = json.loads(Path("data/ucf_pilot/catalog.json").read_text("utf8"))["siblings"]
    jobs = []
    for prefix, label in [
        ("Training-Normal", "Normal"),
        ("/Fighting/", "Conflict"),
        ("/RoadAccidents/", "Traffic"),
    ]:
        candidates = [
            x for x in files if prefix in x["rfilename"] and Path(x["rfilename"]).name in train
        ]
        for i, x in enumerate(sorted(candidates, key=lambda a: (a["size"], a["rfilename"]))[:20]):
            jobs.append((x, label, "val" if i % 5 == 4 else "train"))
    if len(jobs) != 60:
        raise ValueError("Expected 60 videos")
    print("MB", sum(x["size"] for x, _, _ in jobs) / 1e6, flush=True)

    def fetch(job):
        x, label, split = job
        name = Path(x["rfilename"]).name
        download(ROOT / name, SOURCE + x["rfilename"], x["lfs"]["sha256"])
        print(name, flush=True)
        return [name, label, split, x["lfs"]["sha256"]]

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(fetch, jobs))
    with (ROOT / "split.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["file", "label", "split", "sha256"])
        w.writerows(rows)
    encoder()


if __name__ == "__main__":
    main()
