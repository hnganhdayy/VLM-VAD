"""Predict one clip with the frozen CLIP encoder and the fitted video head."""

import argparse
from pathlib import Path
import numpy as np
import cv2
from training_data import ROOT, encoder
from vlm_vad.io import save_json, file_hash
from vlm_vad.learned import CLASSES, features, load_encoder, predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    encoder()
    head = Path("models/video_head.npz")
    net = load_encoder(ROOT / "clip.onnx")
    x = features(a.video, net)
    with np.load(head, allow_pickle=False) as data:
        probs = predict(x, data)
    category = CLASSES[int(probs.argmax())]
    names = {"Conflict": "Xung đột", "Traffic": "Tai nạn giao thông", "Normal": "Bình thường"}
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    save_json(
        out / "video.json",
        dict(
            level="whole_video",
            prediction=category,
            scores=dict(zip(CLASSES, probs.tolist())),
            model_sha256=file_hash(head),
        ),
    )
    lines = ["Dự đoán cho cả video", names[category], ""] + [
        f"{names[k]}   {s:.3f}" for k, s in zip(CLASSES, probs)
    ]
    lines += [
        "",
        "Mô hình luôn chọn một trong ba nhóm. Điểm chưa hiệu chuẩn. Hãy xem lại video gốc, nhất là khi có nhiều sự việc.",
    ]
    (out / "ket-qua.txt").write_text("\n".join(lines), "utf-8-sig")
    print(*lines, sep="\n")
    if a.render:
        cap = cv2.VideoCapture(str(a.video))
        w, h = int(cap.get(3)), int(cap.get(4))
        pad = max(0, 480 - w)
        writer = cv2.VideoWriter(
            str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(5), (w + pad, h + 82)
        )
        try:
            if not writer.isOpened():
                raise RuntimeError("Cannot encode video")
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                canvas = cv2.copyMakeBorder(
                    frame, 0, 82, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(30, 29, 20)
                )
                cv2.putText(
                    canvas,
                    "Whole clip prediction: " + category,
                    (14, h + 30),
                    0,
                    0.62,
                    (160, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "   ".join(f"{k} {v:.2f}" for k, v in zip(CLASSES, probs)),
                    (14, h + 62),
                    0,
                    0.52,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                writer.write(canvas)
                count += 1
            if count != int(cap.get(7)):
                raise ValueError("Incomplete decode")
        finally:
            writer.release()
            cap.release()


if __name__ == "__main__":
    main()
