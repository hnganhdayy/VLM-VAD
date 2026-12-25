from pathlib import Path
import json
from datetime import datetime

root = Path("runs/qwen290")
p = json.loads((root / "progress.json").read_text())
sets = []
for key in p["counts"]:
    files = list((root / key / "predictions").glob("*.json"))
    sets.append({f.stem for f in files})
    print(f"{key:20} {len(files):3}/290 video")
done = set.intersection(*sets)
segments = sum(
    len(json.loads(f.read_text(encoding="utf8"))["segments"])
    for f in (root / "a4_more_frames/predictions").glob("*.json")
    if f.stem in done
)
print(f"Đủ năm cấu hình: {len(done)}/290 video, {segments}/4770 đoạn.")
print("Bước gần nhất:", p["stage"], p["video"] or "")
log = root / "worker.log"
print("Nhật ký lúc", datetime.fromtimestamp(log.stat().st_mtime).strftime("%d/%m %H:%M:%S"))
with log.open("rb") as stream:
    stream.seek(max(0, log.stat().st_size - 2048))
    print(stream.read().decode(errors="replace").strip().splitlines()[-1])
