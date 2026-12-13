"""Small local launcher: video -> inference -> score figure. No web UI."""

import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from vlm_vad.config import load_config
from vlm_vad.pipeline import run
from vlm_vad.evaluation import plot_prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/local_ollama.yaml")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path, help="New output folder")
    parser.add_argument(
        "--render", action="store_true", help="Export silent review MP4 with segment scores"
    )
    args = parser.parse_args()
    video = args.video
    if video is None:
        entered = input("Duong dan video (Enter de dung clip thu): ").strip().strip('"')
        video = Path(entered) if entered else Path("data/smoke.webm")
        if not entered and not video.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("make_smoke_video.py")),
                    "--output",
                    str(video),
                ],
                check=True,
            )
    if not video.is_file():
        raise ValueError(f"Khong tim thay video: {video}")
    output = args.output or Path("runs") / ("demo_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    config = load_config(args.config)
    run(
        [{"video_id": "video", "video_path": str(video.resolve()), "split": "custom"}],
        config,
        output,
    )
    plot_prediction(output / "predictions/video.json", output / "score.png")
    from vlm_vad.io import read_json

    prediction = output / "predictions/video.json"
    events = read_json(prediction)["events"]
    lines = [
        f"{e['start']:.1f}-{e['end']:.1f}s  {e['category']}  {e['peak_score']:.3f}  {e['reason']}"
        for e in events
    ]
    summary = "\n".join(lines) or "Khong co doan vuot nguong. Hay kiem tra video goc neu can."
    (output / "events.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    if args.render:
        from render_demo import render

        render(video, prediction, output / "review.mp4")
    print("\nDa xong. Ket qua:", output.resolve())
    print("Do thi: score.png | Bang diem: predictions/video.csv")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDa dung. Xem README de chay tiep bang --resume.")
        sys.exit(130)
    except Exception as exc:
        print(f"LOI: {exc}\nKiem tra model server va duong dan video.", file=sys.stderr)
        sys.exit(1)
