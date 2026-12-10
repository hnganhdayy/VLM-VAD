"""Repair local paths after extracting the Windows environment snapshot."""

from pathlib import Path
import re
import subprocess


def repair(root):
    root = Path(root).resolve()
    candidates = list((root / ".runtime/python").glob("cpython-*/python.exe"))
    versioned = [p for p in candidates if re.match(r"cpython-\d+\.\d+\.\d+-", p.parent.name)]
    candidates = versioned or candidates
    if len(candidates) != 1:
        raise ValueError("Expected one bundled Python installation")
    # uv's Windows launcher embeds the original Python path. Recreate just the
    # venv launchers with the bundled interpreter; installed packages are kept.
    subprocess.run(
        [str(candidates[0]), "-m", "venv", "--without-pip", str(root / ".venv")], check=True
    )
    config = root / ".venv/pyvenv.cfg"
    lines = config.read_text("utf-8").splitlines()
    lines = [
        f"home = {candidates[0].parent}" if line.startswith("home =") else line for line in lines
    ]
    config.write_text("\n".join(lines) + "\n", "utf-8")
    matches = list(
        (root / ".venv/Lib/site-packages").glob("__editable__.vision_group_vlm_vad-*.pth")
    )
    if len(matches) != 1:
        raise ValueError("Expected one editable project installation")
    pth = matches[0]
    pth.write_text(str(root) + "\n", "utf-8")
    print("Environment paths updated:", root)
    print(
        "Use .venv/Scripts/python.exe -m pip or -m pytest; bundled console wrappers may retain the original path."
    )


if __name__ == "__main__":
    repair(Path(__file__).resolve().parents[1])
