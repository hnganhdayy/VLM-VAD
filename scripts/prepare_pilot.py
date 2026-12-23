from pathlib import Path
import argparse
import csv
import hashlib
import json
import zipfile
import httpx
import cv2
import numpy as np

root = Path("data/ucf_pilot")
root.mkdir(parents=True, exist_ok=True)


def fetch(name, url, expected):
    path = root / name
    if not path.exists():
        response = httpx.get(url, follow_redirects=True, timeout=90)
        response.raise_for_status()
        path.write_bytes(response.content)
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected checksum for {name}")


fetch(
    "labels.zip",
    "https://www.crcv.ucf.edu/projects/real-world/Temporal_Anomaly_Annotation_For_Testing_Videos.zip",
    "3b11863138b766351ed8893159ca94d8f7465abf1278f2b63c7058463abdfa79",
)
fetch(
    "catalog.json",
    "https://huggingface.co/api/datasets/AllenXeon/ucf_crime/revision/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d?blobs=true",
    None,
)
d = json.loads((root / "catalog.json").read_text("utf8"))
if d["sha"] != "84441ac4fa14521ff8cf2373b53eb0894c3ecd3d":
    raise ValueError("Unexpected dataset revision")
z = zipfile.ZipFile(root / "labels.zip")
lines = [
    line.split()
    for line in z.read(next(x for x in z.namelist() if x.endswith(".txt"))).decode().splitlines()
    if line.strip()
]
ann = {x[0]: x[1:] for x in lines}
if len(ann) != 290:
    raise ValueError("Expected 290 source annotations")
chosen = []
parser = argparse.ArgumentParser()
parser.add_argument("--events", action="store_true")
parser.add_argument("--extra", action="store_true", help="Take the next two files per event group")
args = parser.parse_args()
if args.extra and not args.events:
    parser.error("--extra needs --events")
for key, n in (
    [("Testing_Normal", 2), ("/Fighting/", 2), ("/RoadAccidents/", 2)]
    if args.events
    else [
        ("Testing_Normal", 2),
        ("/Burglary/", 1),
        ("/Robbery/", 1),
        ("/RoadAccidents/", 1),
        ("/Shoplifting/", 1),
    ]
):
    opts = [
        x
        for x in d["siblings"]
        if key in x["rfilename"]
        and Path(x["rfilename"]).name in ann
        and not any(a in x["rfilename"] for a in ["Robbery102", "Burglary079", "Videos_722"])
    ]
    print(key, len(opts), flush=True)
    offset = n if args.extra else 0
    chosen += sorted(opts, key=lambda x: x["size"])[offset : offset + n]
rows = []
for x in chosen:
    name = Path(x["rfilename"]).name
    dest = root / name
    if not dest.exists():
        r = httpx.get(
            "https://huggingface.co/datasets/AllenXeon/ucf_crime/resolve/"
            + d["sha"]
            + "/"
            + x["rfilename"],
            follow_redirects=True,
            timeout=100,
        )
        if r.status_code != 200:
            raise RuntimeError((name, r.status_code))
        if hashlib.sha256(r.content).hexdigest() != x["lfs"]["sha256"]:
            raise ValueError(name)
        dest.write_bytes(r.content)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != x["lfs"]["sha256"]:
        raise ValueError(name)
    c = cv2.VideoCapture(str(dest))
    count = int(c.get(7))
    fps = c.get(5)
    ok = c.read()[0]
    c.release()
    if not ok or count < 1 or fps <= 0:
        raise ValueError(name)
    a = ann[name]
    y = np.zeros(count, dtype=np.uint8)
    for i, j in zip(a[1::2], a[2::2]):
        if i == j == "-1":
            continue
        if not 1 <= int(i) <= int(j) <= count:
            raise ValueError((name, i, j, count))
        y[int(i) - 1 : int(j)] = 1
    np.save(dest.with_suffix(".npy"), y)
    print(name, round(count / fps, 1), int(y.sum()), flush=True)
    rows.append([dest.stem, name, dest.stem + ".npy", "dev"])
if len(rows) != 6:
    raise ValueError("Incomplete pilot")
with (root / ("extra.csv" if args.extra else "events.csv" if args.events else "pilot.csv")).open(
    "w", newline=""
) as f:
    w = csv.writer(f)
    w.writerow(
        ["video_id", "video_path", "label_path", "split"] + (["event_group"] if args.events else [])
    )
    if args.events:
        for row in rows:
            row.append(
                "Normal"
                if row[0].startswith("Normal_")
                else "Traffic"
                if row[0].startswith("RoadAccidents")
                else "Conflict"
            )
    w.writerows(rows)
