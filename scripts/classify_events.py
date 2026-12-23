import argparse
import csv
import time
from pathlib import Path
from dataclasses import replace
import numpy as np
from vlm_vad.backends import make_backend
from vlm_vad.events import classify, group
from vlm_vad.config import load_config
from vlm_vad.io import load_manifest, save_json
from vlm_vad.evaluation import evaluate_manifest, plot_prediction
from render_demo import render


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", type=Path)
    g.add_argument("--manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--config", default="configs/ubuntu_review_7b.yaml")
    p.add_argument("--render", action="store_true")
    p.add_argument("--layout", choices=["grid", "sequence", "short", "motion"], default="grid")
    p.add_argument("--roi", nargs=4, type=float, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    a = p.parse_args()
    cfg = replace(
        load_config(a.config),
        segment_seconds=2.5 if a.layout == "short" else 5,
        frames_per_segment=4 if a.layout == "short" else 9,
        smoothing_window=1,
        context_radius=0,
        image_size=480 if a.layout == "short" else 320,
        visual_review=False,
    )
    rows = (
        load_manifest(a.manifest, require_labels=True)
        if a.manifest
        else [{"video_id": "video", "video_path": str(a.video)}]
    )
    out = a.output
    out.mkdir(exist_ok=True, parents=True)
    summary = []
    timeline = []
    cached = 0
    started = time.monotonic()
    backend = make_backend(cfg)
    try:
        for row in rows:
            key = row["video_id"]
            cached += int((out / "observations" / (key + ".json")).exists())
            pred = classify(row["video_path"], key, cfg, backend, out, a.layout, a.roi)
            best = max(pred["segments"], key=lambda s: s["score"])
            label = group(best["category"]) if best["score"] >= cfg.threshold else "NoAlert"
            entry = dict(
                video=key,
                prediction=label,
                peak=best["score"],
                start=best["start"],
                end=best["end"],
                reason=best["reason"],
                events=pred["events"],
            )
            if a.manifest:
                y = np.load(row["label_path"], allow_pickle=False)
                expected = row["event_group"]
                if expected not in {"Normal", "Traffic", "Conflict", "Other"} or (
                    expected == "Normal"
                ) != (not y.any()):
                    raise ValueError("Check event_group")
                entry["reference"] = expected
                times = np.arange(len(y)) / pred["metadata"]["fps"]
                hit = any(
                    group(s["category"]) == expected
                    and s["score"] >= cfg.threshold
                    and y[(times >= s["start"]) & (times < s["end"])].any()
                    for s in pred["segments"]
                )
                entry["matched"] = bool(
                    label == "NoAlert" if expected == "Normal" else label == expected and hit
                )
            summary.append(entry)
            for seg in pred["segments"]:
                timeline.append(
                    [
                        key,
                        seg["start"],
                        seg["end"],
                        group(seg["category"]),
                        seg["score"],
                        int(seg["score"] >= cfg.threshold),
                        seg["reason"],
                    ]
                )
            print(key, label, best["score"], best["reason"], flush=True)
            source = out / "predictions" / (key + ".json")
            plot_prediction(source, out / (key + ".png"), row.get("label_path"))
            if a.render:
                from tempfile import TemporaryDirectory

                with TemporaryDirectory(dir=out) as tmp:
                    target = Path(tmp) / "review.mp4"
                    render(row["video_path"], source, target)
                    target.replace(out / (key + ".mp4"))
    finally:
        backend.close()
    stats = dict(
        method=f"direct-{a.layout}-v1", videos=summary, elapsed_seconds=time.monotonic() - started
    )
    stats["roi"] = a.roi
    stats["videos_with_existing_cache"] = cached
    if a.manifest:
        stats["by_group"] = {
            ref: {
                "matched": sum(v["matched"] for v in summary if v["reference"] == ref),
                "total": sum(v["reference"] == ref for v in summary),
            }
            for ref in sorted({v["reference"] for v in summary})
        }
        stats["matched"] = sum(s["matched"] for s in summary)
        evaluate_manifest(a.manifest, out / "predictions", out / "metrics.json")
    save_json(out / "summary.json", stats)
    names = {
        "Traffic": "Tai nạn giao thông",
        "Conflict": "Xung đột",
        "NoAlert": "Không có cảnh báo",
        "Other": "Bất thường khác",
        "Uncertain": "Chưa rõ",
    }
    names["Normal"] = "Hoạt động thông thường"
    with (out / "timeline.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["Video", "Từ (s)", "Đến (s)", "Nhóm dự đoán", "Điểm", "Cảnh báo", "Mô tả của mô hình"]
        )
        for key, start, end, label, score, alert, reason in timeline:
            if reason.lstrip().startswith(("=", "+", "-", "@")):
                reason = "'" + reason
            writer.writerow([key, start, end, names.get(label, label), score, alert, reason])
    lines = [
        "Kết quả dự đoán để xem lại. Điểm không phải xác suất.",
        "Không có cảnh báo vẫn có thể bỏ sót sự việc.",
        "",
    ]
    for entry in summary:
        lines.append(f"{entry['video']} — {names[entry['prediction']]} — {entry['peak']:.2f}")
        if not entry["events"]:
            lines.append(f"  Đoạn có điểm cao nhất {entry['start']:.1f}–{entry['end']:.1f}s")
        for event in entry["events"]:
            lines.append(
                f"{event['start']:.1f}–{event['end']:.1f}s  {names.get(group(event['category']), event['category'])}  {event['peak_score']:.2f}  {event['reason']}"
            )
    (out / "events.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(out.resolve())


if __name__ == "__main__":
    main()
