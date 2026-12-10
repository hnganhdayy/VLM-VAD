import argparse
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
from .config import load_config
from .evaluation import evaluate_manifest, plot_prediction
from .io import load_manifest, safe_id
from .metrics import evaluate
from .pipeline import run


def parser():
    p = argparse.ArgumentParser(
        description="VLM-VAD: training-free video anomaly research. No web server required."
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("infer", "run"):
        task = sub.add_parser(
            name, help="Analyze one video" if name == "infer" else "Run an experiment manifest"
        )
        task.add_argument("--config", required=True, type=Path)
        task.add_argument("--output", required=True, type=Path)
        task.add_argument("--resume", action="store_true")
        task.add_argument("--stage", choices=["all", "caption", "score"], default="all")
        task.add_argument(
            "--captions-from",
            type=Path,
            help="Reuse compatible completed captions from an earlier run",
        )
        if name == "infer":
            task.add_argument("--video", required=True, type=Path)
            task.add_argument("--video-id", default="custom_video")
        else:
            task.add_argument("--manifest", required=True, type=Path)
    task = sub.add_parser("evaluate", help="Strict global frame-level AUC and AP")
    task.add_argument("--manifest", required=True, type=Path)
    task.add_argument("--predictions", required=True, type=Path)
    task.add_argument("--output", required=True, type=Path)
    task.add_argument("--raw", action="store_true")
    task = sub.add_parser("plot", help="Export a static score/label figure")
    task.add_argument("--prediction", required=True, type=Path)
    task.add_argument("--output", required=True, type=Path)
    task.add_argument("--labels", type=Path)
    sub.add_parser("sanity-check", help="Random and oracle checks required by the research plan")
    task = sub.add_parser("make-manifest", help="Index videos without downloading any dataset")
    task.add_argument("--videos", required=True, type=Path)
    task.add_argument("--output", required=True, type=Path)
    task.add_argument("--split", required=True, choices=["train", "dev", "test", "custom"])
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("infer", "run"):
            config = load_config(args.config)
            rows = (
                load_manifest(args.manifest)
                if args.command == "run"
                else [
                    {
                        "video_id": safe_id(args.video_id),
                        "video_path": str(args.video.resolve()),
                        "split": "custom",
                    }
                ]
            )
            result = run(rows, config, args.output, args.resume, args.stage, args.captions_from)
            print(
                json.dumps(
                    {"status": result["status"], "output": str(args.output.resolve())}, indent=2
                )
            )
        elif args.command == "evaluate":
            result = evaluate_manifest(args.manifest, args.predictions, args.output, args.raw)
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in result.items()
                        if k not in ("details", "evaluated_video_ids")
                    },
                    indent=2,
                )
            )
        elif args.command == "plot":
            plot_prediction(args.prediction, args.output, args.labels)
            print(args.output.resolve())
        elif args.command == "sanity-check":
            rng = np.random.default_rng(42)
            labels = rng.integers(0, 2, 50000)
            random = evaluate(labels, rng.random(len(labels)))
            oracle = evaluate(labels, labels)
            assert abs(random["roc_auc"] - 0.5) < 0.02
            assert abs(random["average_precision"] - random["positive_ratio"]) < 0.02
            assert oracle["roc_auc"] == oracle["average_precision"] == 1
            print(json.dumps({"passed": True, "random": random, "oracle": oracle}, indent=2))
        elif args.command == "make-manifest":
            paths = sorted(
                p
                for p in args.videos.rglob("*")
                if p.suffix.lower() in (".mp4", ".webm", ".avi", ".mov", ".mkv")
            )
            if not paths:
                raise ValueError("No videos found")
            rows = []
            ids = set()
            for path in paths:
                identifier = safe_id(path.stem)
                if identifier in ids:
                    raise ValueError(f"Duplicate video filename stem: {identifier}")
                ids.add(identifier)
                rows.append(
                    {
                        "video_id": identifier,
                        "video_path": os.path.relpath(path.resolve(), args.output.parent.resolve()),
                        "label_path": "",
                        "split": args.split,
                    }
                )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=["video_id", "video_path", "label_path", "split"]
                )
                writer.writeheader()
                writer.writerows(rows)
            print(f"Indexed {len(rows)} videos: {args.output}")
    except KeyboardInterrupt:
        print("Interrupted. Saved stage artifacts can be resumed with --resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
