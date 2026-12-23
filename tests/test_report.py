import numpy as np
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report290 import make_labels, partition  # noqa: E402


def test_bounds():
    assert list(make_labels(["Fighting", "2", "3", "5", "8"], 6)) == [0, 1, 1, 0, 1, 1]
    with pytest.raises(ValueError):
        make_labels(["Fighting", "2", "10", "-1", "-1"], 6)
    assert not make_labels(["Normal", "-1", "-1", "-1", "-1"], 10).any()


def test_equal_time_bins():
    head = np.load("models/video_head.npz", allow_pickle=False)
    z = np.random.default_rng(7).normal(size=(16, 512))
    score, probs = partition(z, 51, 4, 1, head)
    assert len(score) == 51
    np.testing.assert_allclose(score[[0, 13, 26, 39]], 1 - probs[:, 0])
    assert score[12] == score[0] and score[38] == score[26]
    smoothed, _ = partition(z, 51, 4, 3, head)
    assert smoothed[13] == pytest.approx(score[[0, 13, 26]].mean())
