"""Windows video review window for the CLIP classifier running under WSL."""

import argparse
import ctypes
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image, ImageTk, ImageGrab
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/ucf_pilot/RoadAccidents021_x264.mp4"
NAMES = {"Traffic": "Tai nạn giao thông", "Conflict": "Xung đột", "Normal": "Bình thường"}
INK = "#102f40"
TEAL = "#006e64"
PAPER = "#f1f6f5"
WHITE = "#ffffff"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path)
    parser.add_argument("--left", type=int, default=80)
    args = parser.parse_args()
    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    root.title("VLM-VAD   /   Phân loại video giám sát")
    root.geometry(f"1280x720+{args.left}+130")
    root.resizable(False, False)
    root.configure(bg=PAPER)

    def label(text, x, y, w, h, size=15, fg=INK, bg=PAPER, bold=False):
        obj = tk.Label(
            root,
            text=text,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            anchor="w",
            justify="left",
            fg=fg,
            bg=bg,
        )
        obj.place(x=x, y=y, width=w, height=h)
        return obj

    def button(text, x, w, callback):
        b = tk.Button(
            root,
            text=text,
            command=callback,
            relief="flat",
            cursor="hand2",
            bg=TEAL,
            fg=WHITE,
            activebackground="#138979",
            activeforeground=WHITE,
            font=("Segoe UI", 14, "bold"),
        )
        b.place(x=x, y=101, width=w, height=51)
        return b

    label("     VLM-VAD      /      Phân loại video giám sát", 0, 0, 1280, 74, 20, WHITE, INK, True)
    label("CLIP    •    Ubuntu 24.04", 986, 0, 285, 74, 15, "#97e5d6", INK)
    title = label("Chọn một video hoặc dùng video mẫu", 444, 100, 790, 54, 16)
    view = label("", 38, 178, 720, 472, 22, WHITE, INK)
    view.configure(anchor="center", text="Chưa chọn video")
    label("DỰ ĐOÁN CHO CẢ VIDEO", 806, 190, 440, 38, 14, TEAL, bold=True)
    headline = label("Chờ phân tích", 805, 232, 451, 65, 25, bold=True)
    fields = {}
    for i, key in enumerate(("Normal", "Conflict", "Traffic")):
        y = 328 + i * 61
        label(NAMES[key], 808, y, 280, 46, 17)
        fields[key] = label("—", 1110, y, 125, 46, 18, TEAL, bold=True)
    label(
        "Điểm cao nhất quyết định nhãn dự đoán.\nHãy kiểm tra lại với video gốc.",
        808,
        554,
        460,
        92,
        15,
        "#405969",
    )
    status = label("Sẵn sàng", 38, 661, 1200, 46, 14, TEAL)
    state = {"path": None, "cap": None, "start": 0, "job": None, "run": None}

    def display(frame):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scale = min(720 / img.width, 472 / img.height)
        im = ImageTk.PhotoImage(img.resize((int(img.width * scale), int(img.height * scale))))
        view.configure(image=im, text="")
        view.image = im

    def select(p):
        if not p:
            return
        p = Path(p)
        cap = cv2.VideoCapture(str(p))
        ok, img = cap.read()
        cap.release()
        if not ok:
            status.configure(text="Không đọc được tệp này.")
            return
        if state["cap"]:
            state["cap"].release()
        state.update(path=p, cap=None)
        display(img)
        title.configure(text=p.name)
        headline.configure(text="Chờ phân tích")
        for field in fields.values():
            field.configure(text="—")
        status.configure(text="Đã mở video. Nhấn Phân tích để chạy mô hình trên máy.")
        go.configure(state="normal")

    def playback():
        c = state["cap"]
        if c is None:
            return
        ok, img = c.read()
        if not ok:
            c.release()
            state["cap"] = None
            if args.record:
                root.after(2700, root.destroy)
            return
        display(img)
        due = state["start"] + c.get(1) / c.get(5)
        root.after(max(1, int(1000 * (due - time.monotonic()))), playback)

    def check():
        proc = state["job"]
        if proc.poll() is None:
            status.configure(
                text=f"Ubuntu đang chạy CLIP trên video đã chọn…   {time.monotonic() - state['start']:.1f} s"
            )
            root.after(120, check)
            return
        for b in (sample, choose, go):
            b.configure(state="normal")
        out = state["run"]
        if proc.returncode:
            status.configure(text="Không thể phân tích. Xem nhật ký trong thư mục runs.")
            headline.configure(text="Lỗi xử lý")
            if args.record:
                root.after(2000, root.destroy)
            return
        result = json.loads((out / "video.json").read_text("utf8"))
        headline.configure(text=NAMES[result["prediction"]])
        for key, field in fields.items():
            field.configure(text=f"{result['scores'][key]:.3f}".replace(".", ","))
        status.configure(
            text="Đã lưu kết quả tại   runs / " + out.name + "   •   Đang phát lại video gốc"
        )
        state.update(cap=cv2.VideoCapture(str(state["path"])), start=time.monotonic())
        playback()

    def analyse():
        if state["cap"]:
            state["cap"].release()
            state["cap"] = None
        for b in (sample, choose, go):
            b.configure(state="disabled")
        run = ROOT / "runs" / datetime.now().strftime("clip_%Y%m%d_%H%M%S_%f")
        run.parent.mkdir(exist_ok=True)

        def linux(path):
            return "/mnt/" + path.drive[0].lower() + path.as_posix()[2:]

        cmd = [
            "wsl.exe",
            "-d",
            "Ubuntu-24.04",
            "--cd",
            linux(ROOT),
            "--",
            "bash",
            "scripts/learn.sh",
            "--video",
            linux(state["path"]),
            "--output",
            "runs/" + run.name,
            "--render",
        ]
        with run.with_suffix(".log").open("wb") as log:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW
            )
        state.update(job=proc, run=run, start=time.monotonic())
        headline.configure(text="Đang xử lý…")
        check()

    choose = button(
        "Chọn video",
        38,
        172,
        lambda: select(filedialog.askopenfilename(initialdir=str(ROOT / "data"))),
    )
    sample = button("Dùng video mẫu", 224, 198, lambda: select(SAMPLE))
    go = button("Phân tích", 1060, 182, analyse)
    title.place_configure(width=605)
    go.configure(state="disabled")
    if args.record:
        if not SAMPLE.is_file():
            raise FileNotFoundError(SAMPLE)
        root.update()
        hwnd = root.winfo_id()
        recorder = cv2.VideoWriter(
            str(args.record), cv2.VideoWriter_fourcc(*"MJPG"), 15, (1280, 720)
        )
        if not recorder.isOpened():
            raise IOError("Cannot start recording")
        stamp = time.monotonic()
        n = 0

        def grab():
            nonlocal n
            img = ImageGrab.grab(window=hwnd)
            if img.size != (1280, 720):
                img = img.resize((1280, 720))
            frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            while n <= int(15 * (time.monotonic() - stamp)):
                recorder.write(frame)
                n += 1
            root.after(45, grab)

        def activate(b):
            b.configure(bg="#159888", relief="sunken")
            root.after(420, b.invoke)
            root.after(550, lambda: b.configure(bg=TEAL, relief="flat"))

        root.after(230, grab)
        root.after(1500, lambda: activate(sample))
        root.after(3700, lambda: activate(go))
        root.after(120000, root.destroy)
    root.mainloop()
    if args.record:
        recorder.release()
        print(state["run"], n, flush=True)
        if not state["run"] or not (state["run"] / "video.json").exists():
            raise RuntimeError("Demo failed")


if __name__ == "__main__":
    main()
