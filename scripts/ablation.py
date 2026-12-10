"""Generate a five-row ablation plan; inference requires explicit --execute."""

import argparse
from dataclasses import replace
from pathlib import Path
import yaml
from vlm_vad.config import load_config
from vlm_vad.io import load_manifest, save_json
from vlm_vad.pipeline import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    base = load_config(a.config)
    if base.frames_per_segment > 16:
        raise ValueError("Use at most 16 base frames so the final ablation can double sampling.")
    variants = [
        ("a0_generic", replace(base, score_prompt="generic", context_radius=0, smoothing_window=1)),
        (
            "a1_taxonomy",
            replace(base, score_prompt="taxonomy", context_radius=0, smoothing_window=1),
        ),
        (
            "a2_context",
            replace(base, score_prompt="taxonomy", context_radius=1, smoothing_window=1),
        ),
        (
            "a3_smoothing",
            replace(base, score_prompt="taxonomy", context_radius=1, smoothing_window=3),
        ),
        (
            "a4_more_frames",
            replace(
                base,
                score_prompt="taxonomy",
                context_radius=1,
                smoothing_window=3,
                frames_per_segment=min(32, base.frames_per_segment * 2),
            ),
        ),
    ]
    a.output.mkdir(parents=True, exist_ok=True)
    for name, config in variants:
        path = a.output / (name + ".yaml")
        content = yaml.safe_dump(config.to_dict(), sort_keys=False)
        if path.exists() and path.read_text("utf-8") != content:
            raise ValueError(f"Refusing to replace different planned config: {path}")
        path.write_text(content, "utf-8")
    save_json(
        a.output / "plan.json",
        {
            "variants": [name for name, _ in variants],
            "note": "a1-a3 reuse a0 captions; runtime is incremental, not standalone end-to-end cost. No scores are fabricated.",
        },
    )
    if a.execute:
        rows = load_manifest(a.manifest)
        for i, (name, config) in enumerate(variants):
            reuse = a.output / "a0_generic" if i in (1, 2, 3) else None
            run(rows, config, a.output / name, a.resume, captions_from=reuse)
    else:
        print(f"Plan written to {a.output}. Add --execute to run real inference.")


if __name__ == "__main__":
    main()
