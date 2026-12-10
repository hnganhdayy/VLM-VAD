"""Create a synthetic geometric clip for engineering tests, never a benchmark."""

import argparse
from pathlib import Path
import cv2
import numpy as np

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.output.suffix.lower() != ".webm":
        raise ValueError("Use a .webm filename")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(a.output), cv2.VideoWriter_fourcc(*"VP80"), 12, (480, 270))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create VP8/WebM video")
    try:
        for i in range(144):
            frame = np.full((270, 480, 3), (220, 231, 227), np.uint8)
            cv2.rectangle(frame, (0, 100), (480, 225), (70, 77, 86), -1)
            for x in range(0, 480, 65):
                cv2.rectangle(frame, (x, 160), (x + 35, 163), (235, 235, 235), -1)
            x = 20 + (i * 2) % 360
            cv2.rectangle(frame, (x, 115), (x + 55, 143), (160, 125, 45), -1)
            cv2.rectangle(frame, (x + 10, 107), (x + 40, 135), (185, 160, 85), -1)
            cv2.circle(frame, (x + 10, 144), 6, (25, 25, 25), -1)
            cv2.circle(frame, (x + 45, 144), 6, (25, 25, 25), -1)
            cv2.putText(
                frame,
                "SYNTHETIC ENGINEERING TEST",
                (18, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (45, 65, 55),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    print(a.output.resolve())
