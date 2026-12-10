"""Draw saved segment scores on a video for inspecting a run."""

import argparse
import json
from pathlib import Path
import cv2


def render(video, prediction, output):
    result = json.loads(Path(prediction).read_text("utf-8"))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(3)), int(cap.get(4))
    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Cannot read video")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        cap.release()
        raise FileExistsError(output)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height + 100)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create MP4")
    segments, index, frame_index = result["segments"], 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            time = frame_index / fps
            while index + 1 < len(segments) and time >= segments[index]["end"]:
                index += 1
            segment = segments[index]
            canvas = cv2.copyMakeBorder(
                frame, 0, 100, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32)
            )
            line = f"{time:5.1f}s | score {segment['score']:.2f} | {segment['category']}"
            cv2.putText(
                canvas,
                line,
                (15, height + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            cv2.rectangle(canvas, (15, height + 43), (width - 15, height + 55), (75, 75, 75), -1)
            score_width = int((width - 30) * segment["score"])
            if score_width:
                cv2.rectangle(
                    canvas, (15, height + 43), (15 + score_width, height + 55), (70, 160, 230), -1
                )
            cv2.putText(
                canvas,
                "Model output - synthetic demo, not a benchmark",
                (15, height + 81),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (190, 190, 190),
                1,
                cv2.LINE_AA,
            )
            writer.write(canvas)
            frame_index += 1
    finally:
        writer.release()
        cap.release()
    if frame_index != result["metadata"]["frame_count"]:
        raise ValueError("Decoded frame count does not match prediction")
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    render(args.video, args.prediction, args.output)
