from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse
import yaml


@dataclass(frozen=True)
class Config:
    backend: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    vision_model: str = "qwen2.5vl:3b"
    text_model: str = "qwen2.5:3b"
    vision_revision: str = "main"
    text_revision: str = "main"
    load_in_4bit: bool = True
    allow_remote: bool = False
    segment_seconds: float = 8.0
    frames_per_segment: int = 4
    image_size: int = 640
    context_radius: int = 1
    smoothing_window: int = 3
    threshold: float = 0.65
    seed: int = 42
    max_new_tokens: int = 512
    num_ctx: int = 8192
    caption_prompt: str = "caption"
    score_prompt: str = "taxonomy"
    visual_review: bool = False

    def validate(self):
        for name in (
            "frames_per_segment",
            "image_size",
            "context_radius",
            "smoothing_window",
            "seed",
            "max_new_tokens",
            "num_ctx",
        ):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in ("allow_remote", "load_in_4bit", "visual_review"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if self.backend not in ("ollama", "openai", "huggingface"):
            raise ValueError("backend must be ollama, openai or huggingface")
        if not self.vision_model.strip() or not self.text_model.strip():
            raise ValueError("Model identifiers must not be empty")
        if not 0 < self.segment_seconds <= 120 or not 1 <= self.frames_per_segment <= 32:
            raise ValueError("Invalid segment_seconds or frames_per_segment")
        if not 64 <= self.image_size <= 2048 or not 0 <= self.context_radius <= 10:
            raise ValueError("Invalid image_size or context_radius")
        if self.smoothing_window not in range(1, 102, 2) or not 0 <= self.threshold <= 1:
            raise ValueError("smoothing_window must be positive odd; threshold must be in [0,1]")
        if not 64 <= self.max_new_tokens <= 4096 or self.num_ctx < 1024:
            raise ValueError("Invalid token budget")
        if self.caption_prompt not in (
            "caption",
            "caption_evidence",
            "caption_brief",
        ) or self.score_prompt not in (
            "taxonomy",
            "generic",
            "taxonomy_evidence",
        ):
            raise ValueError("Unknown prompt preset")
        if self.visual_review and (
            self.backend != "ollama" or self.text_model != self.vision_model
        ):
            raise ValueError("Visual review needs one Ollama vision model for both stages")
        if self.backend != "huggingface":
            url = urlparse(self.base_url)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError("base_url must be an HTTP(S) endpoint without credentials/query")
            if url.hostname not in ("127.0.0.1", "localhost", "::1") and not self.allow_remote:
                raise ValueError("Set allow_remote: true to send frames to a remote model server")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path):
    values = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError("Config must be a YAML mapping")
    try:
        config = Config(**values)
    except TypeError as exc:
        raise ValueError(f"Unknown config field: {exc}") from exc
    return config.validate()
