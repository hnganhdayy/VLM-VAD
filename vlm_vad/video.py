import math
import cv2
from PIL import Image


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, frame = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0 or not math.isfinite(count) or count < 1:
            raise ValueError(f"Unreadable video: {path}")
        return {
            "fps": fps,
            "frame_count": int(count),
            "duration": count / fps,
            "width": frame.shape[1],
            "height": frame.shape[0],
        }
    finally:
        cap.release()


def sample_segment(path, start, end, count, max_size, roi=None):
    cap = cv2.VideoCapture(str(path))
    images, frame_ids, times = [], [], []
    try:
        fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Evenly sample actual frame indices, avoiding duplicate frames in short segments.
        first, last = max(0, math.ceil(start * fps)), min(total - 1, math.ceil(end * fps) - 1)
        if last < first:
            raise ValueError(f"Empty segment at {start}s")
        n = min(count, last - first + 1)
        indices = [
            first + min(last - first, int((i + 0.5) * (last - first + 1) / n)) for i in range(n)
        ]
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Failed to read frame {index} in {path}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if roi is not None:
                left, top, right, bottom = roi
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError(
                        "ROI must satisfy 0 <= left < right <= 1 and 0 <= top < bottom <= 1"
                    )
                box = tuple(round(v * side) for v, side in zip(roi, image.size * 2))
                image = image.crop(box)
                if min(image.size) < 2:
                    raise ValueError("ROI too small")
            image.thumbnail((max_size, max_size))
            images.append(image)
            frame_ids.append(index)
            times.append(index / fps)
        return images, frame_ids, times
    finally:
        cap.release()
