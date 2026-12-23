import numpy as np
import pytest
from vlm_vad.learned import CLASSES, VERSION, predict


def test_restored_weights():
    model = np.load("models/video_head.npz", allow_pickle=False)
    assert model["weights"].shape == (3, 1024)
    p = predict(np.zeros((2, 1024)), model)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert np.isfinite(p).all()


def test_reject_incompatible_head():
    with pytest.raises(ValueError):
        predict(np.zeros(1024), {"version": "old"})
    with pytest.raises(ValueError):
        predict(np.zeros(1024), {"version": VERSION, "classes": np.array(CLASSES[::-1])})


def test_split_and_scores():
    import csv
    import json
    from pathlib import Path
    from vlm_vad.io import file_hash

    folder = Path("results/supervised")
    with (folder / "videos.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (folder / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    assert len({row["sha256"] for row in rows + audit}) == len(rows) + len(audit)
    for data, name in [(audit, "audit"), ([r for r in rows if r["split"] == "test"], "scores")]:
        meta = json.loads((folder / (name + ".json")).read_text())
        assert meta["model_sha256"] == file_hash("models/video_head.npz")
        matrix = np.zeros((3, 3), int)
        for row in data:
            pred = max(CLASSES, key=lambda label: float(row[label]))
            assert pred == row["prediction"]
            matrix[CLASSES.index(row["reference"]), CLASSES.index(pred)] += 1
        assert matrix.tolist() == meta["matrix"]
        assert matrix.trace() / matrix.sum() == pytest.approx(meta["accuracy"])
