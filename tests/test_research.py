import json
from dataclasses import replace
import cv2
import numpy as np
import pytest
from vlm_vad.config import Config
from vlm_vad.metrics import evaluate, frame_scores, smooth
from vlm_vad.pipeline import run, parse_score
from vlm_vad.evaluation import evaluate_manifest


class TestBackend:
    __test__ = False

    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def identity(self, kind):
        return {"model": "unit-test-only", "kind": kind}

    def release(self):
        pass

    def generate(self, kind, prompt, **kwargs):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("simulated interruption")
        text = (
            "A stationary geometric shape."
            if kind == "vision"
            else json.dumps({"score": 0.2, "category": "Normal", "reason": "No observed anomaly."})
        )
        return {"text": text, "seconds": 0, "usage": {}}


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "test.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    assert writer.isOpened()
    for _ in range(20):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    return [{"video_id": "test", "video_path": str(path), "split": "custom"}]


def test_pipeline_resume_and_configuration_guard(video, tmp_path):
    config = replace(Config(), segment_seconds=1)
    output = tmp_path / "run"
    broken = TestBackend(fail_at=2)
    with pytest.raises(RuntimeError):
        run(video, config, output, backend=broken)
    assert not (output / ".running.lock").exists()
    assert len(json.loads((output / "captions/test.json").read_text())["segments"]) == 1
    backend = TestBackend()
    assert run(video, config, output, resume=True, backend=backend)["status"] == "completed"
    assert backend.calls == 3
    np.testing.assert_allclose(np.load(output / "predictions/test.npy"), 0.2)
    cached = TestBackend()
    run(video, config, output, resume=True, backend=cached)
    assert cached.calls == 0
    with pytest.raises(ValueError, match="Incompatible"):
        run(video, replace(config, seed=43), output, resume=True, backend=cached)


def test_caption_reuse(video, tmp_path):
    config = replace(Config(), segment_seconds=1)
    run(video, config, tmp_path / "first", backend=TestBackend())
    backend = TestBackend()
    run(
        video,
        replace(config, score_prompt="generic"),
        tmp_path / "second",
        captions_from=tmp_path / "first",
        backend=backend,
    )
    assert backend.calls == 2
    with pytest.raises(ValueError, match="reuse rejected"):
        run(
            video,
            replace(config, frames_per_segment=2),
            tmp_path / "third",
            captions_from=tmp_path / "first",
            backend=backend,
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 2, True])
def test_invalid_model_score(value):
    with pytest.raises(ValueError):
        parse_score(json.dumps({"score": value, "category": "Normal", "reason": "test"}))


def test_normal_confidence_is_not_anomaly_severity():
    with pytest.raises(ValueError, match="Normal requires"):
        parse_score('{"score":0.95,"category":"Normal","reason":"Ordinary activity"}')


def test_score_stage_rejects_modified_video(video, tmp_path):
    from pathlib import Path

    config = replace(Config(), segment_seconds=1)
    output = tmp_path / "staged"
    run(video, config, output, stage="caption", backend=TestBackend())
    with Path(video[0]["video_path"]).open("ab") as stream:
        stream.write(b"changed")
    backend = TestBackend()
    with pytest.raises(ValueError, match="Source video changed"):
        run(video, config, output, resume=True, stage="score", backend=backend)
    assert backend.calls == 0
    assert not (output / ".running.lock").exists()


@pytest.mark.parametrize(
    "kwargs", [{"frames_per_segment": 2.5}, {"allow_remote": "false"}, {"smoothing_window": True}]
)
def test_config_types(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()


def test_metrics_and_frame_boundaries():
    assert evaluate([0, 0, 1, 1], [0, 0, 1, 1])["roc_auc"] == 1
    with pytest.raises(ValueError):
        evaluate([0, 0], [0.1, 0.2])
    segments = [{"start": 0, "end": 0.5, "score": 0.1}, {"start": 0.5, "end": 1, "score": 0.9}]
    np.testing.assert_allclose(frame_scores(segments, 4, 4), [0.1, 0.1, 0.9, 0.9])
    with pytest.raises(ValueError, match="cover"):
        frame_scores(segments[:1], 4, 4)
    assert smooth([0, 1, 0], 3) == [0.5, 1 / 3, 0.5]


def test_global_evaluation_keeps_single_class_videos(tmp_path):
    for name, labels in (("normal", [0, 0]), ("anomaly", [1, 1])):
        np.save(tmp_path / f"{name}_labels.npy", labels)
        np.save(tmp_path / f"{name}.npy", labels)
        (tmp_path / f"{name}.avi").touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "video_id,video_path,label_path,split\nnormal,normal.avi,normal_labels.npy,test\nanomaly,anomaly.avi,anomaly_labels.npy,test\n"
    )
    result = evaluate_manifest(manifest, tmp_path, tmp_path / "metrics.json")
    assert result["videos"] == 2 and result["frames"] == 4 and result["roc_auc"] == 1
    np.save(tmp_path / "anomaly.npy", [1])
    with pytest.raises(ValueError):
        evaluate_manifest(manifest, tmp_path, tmp_path / "bad.json")


@pytest.mark.parametrize(
    "kwargs",
    [{"base_url": "https://example.com"}, {"smoothing_window": 2}, {"frames_per_segment": 0}],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs).validate()


def test_ucf_annotation_indexing():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/prepare_ucf_labels.py"
    spec = importlib.util.spec_from_file_location("ucf_labels", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for tokens, convention in (
        (["1", "2"], "one-based-inclusive"),
        (["0", "1"], "zero-based-inclusive"),
        (["0", "2"], "zero-based-half-open"),
    ):
        np.testing.assert_array_equal(
            module.intervals_to_labels(tokens, 4, convention), [1, 1, 0, 0]
        )
    np.testing.assert_array_equal(
        module.intervals_to_labels(["-1", "-1"], 4, "one-based-inclusive"), [0, 0, 0, 0]
    )
    with pytest.raises(ValueError):
        module.intervals_to_labels(["0", "5"], 4, "zero-based-half-open")


def test_review_receives_original_images_without_label(video, tmp_path):
    class Reviewer(TestBackend):
        def generate(self, kind, prompt, **kwargs):
            if kind == "text":
                assert len(kwargs["images"]) == 4
                assert "test.avi" not in prompt
                assert "Review the actual target images" in prompt
            return super().generate(kind, prompt, **kwargs)

    cfg = replace(
        Config(),
        visual_review=True,
        text_model=Config().vision_model,
        caption_prompt="caption_brief",
        score_prompt="taxonomy_evidence",
    )
    backend = Reviewer()
    run(video, cfg, tmp_path / "review", backend=backend)
    assert backend.calls == 2
    with pytest.raises(ValueError, match="Visual review"):
        replace(cfg, text_model="text-only").validate()


def test_review_never_reuses_plain_scores(video, tmp_path):
    cfg = replace(Config(), text_model=Config().vision_model)
    run(video, cfg, tmp_path / "plain", backend=TestBackend())
    with pytest.raises(ValueError, match="Incompatible"):
        run(
            video,
            replace(cfg, visual_review=True),
            tmp_path / "plain",
            resume=True,
            backend=TestBackend(),
        )


def test_distinct_events_do_not_merge():
    from vlm_vad.events import event_intervals

    segments = [
        dict(start=i, end=i + 1, category=cat, score=0.8, reason="visible")
        for i, cat in enumerate(["Assault", "Fighting", "RoadAccidents"])
    ]
    assert [(e["start"], e["end"]) for e in event_intervals(segments, 0.65)] == [(0, 2), (2, 3)]


@pytest.mark.parametrize("layout, count", [("grid", 1), ("sequence", 9), ("short", 1)])
def test_event_inputs_and_resume(video, tmp_path, layout, count):
    from vlm_vad.events import classify, group

    class Visual(TestBackend):
        def generate(self, kind, prompt, **kwargs):
            self.calls += 1
            assert kind == "vision" and len(kwargs["images"]) == count
            assert "test.avi" not in prompt
            return {"text": json.dumps(dict(reason="fixture", category="RoadAccidents", score=0.8))}

    cfg = replace(Config(), frames_per_segment=4 if layout == "short" else 9, smoothing_window=1)
    backend = Visual()
    args = (video[0]["video_path"], "test", cfg, backend, tmp_path)
    for _ in range(2):
        result = classify(*args, layout)
        assert group(result["events"][0]["category"]) == "Traffic"
    assert backend.calls == 1
    with pytest.raises(ValueError, match="settings changed"):
        classify(*args, "sequence" if layout == "grid" else "grid")


def test_normalized_camera_region(video):
    from vlm_vad.video import sample_segment

    path = video[0]["video_path"]
    images, _, _ = sample_segment(path, 0, 1, 2, 64, (0, 0, 0.5, 0.25))
    assert images[0].size == (32, 16)
    with pytest.raises(ValueError, match="ROI"):
        sample_segment(path, 0, 1, 2, 64, (0.5, 0.5, 0.4, 1))


def test_event_region_reaches_model(video, tmp_path):
    from vlm_vad.events import classify

    class CropBackend(TestBackend):
        def generate(self, kind, prompt, **kwargs):
            assert kwargs["images"][0].size == (96, 48)
            return {"text": json.dumps(dict(category="Normal", score=0.1, reason="fixture"))}

    args = (
        video[0]["video_path"],
        "camera",
        replace(Config(), frames_per_segment=9),
        CropBackend(),
        tmp_path,
    )
    classify(*args, roi=(0, 0, 0.5, 0.25))
    with pytest.raises(ValueError, match="settings changed"):
        classify(*args)


def test_motion_uses_image_changes_only():
    from PIL import Image
    from vlm_vad.events import motion_box

    dark = Image.new("L", (100, 100), 0)
    bright = Image.new("L", (100, 100), 255)
    assert motion_box([dark, dark]) is None
    assert motion_box([dark, bright]) is None
    assert motion_box([dark]) is None
    patch = dark.copy()
    patch.paste(255, (75, 75, 95, 95))
    left, top, right, bottom = motion_box([dark, patch])
    assert 0 <= left < 0.75 < 0.95 <= right <= 1
    assert 0 <= top < 0.75 < 0.95 <= bottom <= 1


def test_motion_preserves_timing_and_cache(video, tmp_path):
    from vlm_vad.events import classify

    class Model(TestBackend):
        def generate(self, kind, prompt, **kwargs):
            return {"text": json.dumps(dict(reason="still", category="Normal", score=0.1))}

    args = (
        video[0]["video_path"],
        "scene",
        replace(Config(), frames_per_segment=9),
        Model(),
        tmp_path,
    )
    result = classify(*args, layout="motion")
    assert result["segments"][0]["region"] is None
    assert result["segments"][0]["end"] == 2
    with pytest.raises(ValueError, match="settings changed"):
        classify(*args, layout="grid")
    with pytest.raises(ValueError, match="manual ROI"):
        classify(*args, layout="motion", roi=[0, 0, 1, 1])
