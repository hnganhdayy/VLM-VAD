"""Inference adapters. No web application or UI dependency."""

import base64
import gc
import io
import os
import time
import httpx


class HTTPBackend:
    def __init__(self, config):
        self.config = config
        self.client = httpx.Client(timeout=httpx.Timeout(600, connect=10), trust_env=False)
        self.base = config.base_url.rstrip("/")
        key = os.environ.get("VLM_VAD_API_KEY")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        route = "/api/tags" if config.backend == "ollama" else "/models"
        try:
            response = self.client.get(self.base + route, headers=self.headers)
            response.raise_for_status()
            body = response.json()
            self.catalog = (
                {x["name"]: x for x in body["models"]}
                if config.backend == "ollama"
                else {x["id"]: x for x in body["data"]}
            )
            for model in (config.vision_model, config.text_model):
                if model not in self.catalog:
                    raise ValueError(f"Model not installed: {model}")
        except Exception:
            self.client.close()
            raise

    def identity(self, kind):
        name = self.config.vision_model if kind == "vision" else self.config.text_model
        entry = self.catalog[name]
        return {
            "backend": self.config.backend,
            "model": name,
            "digest": entry.get("digest"),
            "details": entry.get("details"),
            "base_url": self.base,
        }

    def generate(self, kind, prompt, images=None, structured=False):
        encoded = []
        for image in images or []:
            stream = io.BytesIO()
            image.save(stream, format="JPEG", quality=85)
            encoded.append(base64.b64encode(stream.getvalue()).decode())
        name = self.config.vision_model if kind == "vision" else self.config.text_model
        if self.config.backend == "ollama":
            message = {"role": "user", "content": prompt}
            if encoded:
                message["images"] = encoded
            payload = {
                "model": name,
                "messages": [message],
                "stream": False,
                "keep_alive": "2m",
                "options": {
                    "temperature": 0,
                    "seed": self.config.seed,
                    "num_ctx": self.config.num_ctx,
                    "num_predict": self.config.max_new_tokens,
                },
            }
            if structured:
                payload["format"] = structured if isinstance(structured, dict) else "json"
            route = "/api/chat"
        else:
            content = [{"type": "text", "text": prompt}]
            content += [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}
                for image in encoded
            ]
            payload = {
                "model": name,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
                "max_tokens": self.config.max_new_tokens,
                "stream": False,
            }
            route = "/chat/completions"
        started = time.monotonic()
        response = self.client.post(self.base + route, json=payload, headers=self.headers)
        if response.is_error:
            raise RuntimeError(
                f"Model server HTTP {response.status_code}; verify model/VRAM/image support. Response payload omitted to avoid exposing credentials."
            )
        body = response.json()
        text = (
            body["message"]["content"]
            if route == "/api/chat"
            else body["choices"][0]["message"]["content"]
        )
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Model returned an empty response")
        return {
            "text": text.strip(),
            "seconds": time.monotonic() - started,
            "usage": body.get(
                "usage",
                {
                    k: body[k]
                    for k in ("prompt_eval_count", "eval_count", "load_duration")
                    if k in body
                },
            ),
        }

    def release(self):
        pass

    def close(self):
        self.client.close()


class HuggingFaceBackend:
    """Qwen2.5-VL captioner and a causal LM, loaded one stage at a time."""

    def __init__(self, config):
        try:
            import torch
            from transformers import set_seed
            from huggingface_hub import model_info
        except ImportError as exc:
            raise RuntimeError('Install the optional GPU stack: pip install -e ".[hf]"') from exc
        if config.load_in_4bit and not torch.cuda.is_available():
            raise RuntimeError(
                "The 4-bit research adapter requires CUDA; set load_in_4bit: false for CPU (very slow)."
            )
        self.config, self.torch = config, torch
        self.model = self.processor = self.kind = None
        set_seed(config.seed)
        # Resolve branch names before inference so caches are tied to immutable revisions.
        self.revisions = {
            "vision": model_info(config.vision_model, revision=config.vision_revision).sha,
            "text": model_info(config.text_model, revision=config.text_revision).sha,
        }

    def identity(self, kind):
        return {
            "backend": "huggingface",
            "model": self.config.vision_model if kind == "vision" else self.config.text_model,
            "revision": self.revisions[kind],
            "load_in_4bit": self.config.load_in_4bit,
        }

    def prepare(self, kind):
        if self.kind == kind:
            return
        self.release()
        from transformers import (
            AutoProcessor,
            AutoTokenizer,
            AutoModelForCausalLM,
            Qwen2_5_VLForConditionalGeneration,
            BitsAndBytesConfig,
        )

        torch = self.torch
        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
            if torch.cuda.is_available()
            else torch.float32
        )
        name = self.config.vision_model if kind == "vision" else self.config.text_model
        kwargs = {"revision": self.revisions[kind], "device_map": "auto", "torch_dtype": dtype}
        if self.config.load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
        if kind == "vision":
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, **kwargs)
            self.processor = AutoProcessor.from_pretrained(
                name,
                revision=self.revisions[kind],
                min_pixels=64 * 28 * 28,
                max_pixels=512 * 28 * 28,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
            self.processor = AutoTokenizer.from_pretrained(name, revision=self.revisions[kind])
        self.model.eval()
        self.kind = kind

    def generate(self, kind, prompt, images=None, structured=False):
        started = time.monotonic()
        self.prepare(kind)
        if kind == "vision":
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"} for _ in images or []]
                    + [{"type": "text", "text": prompt}],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(text=[text], images=images, return_tensors="pt")
        else:
            text = self.processor.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor([text], return_tensors="pt")
        inputs = inputs.to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.config.max_new_tokens, do_sample=False
            )
        count = inputs["input_ids"].shape[1]
        response = self.processor.batch_decode(output[:, count:], skip_special_tokens=True)[
            0
        ].strip()
        if not response:
            raise ValueError("Model returned empty output")
        return {
            "text": response,
            "seconds": time.monotonic() - started,
            "usage": {"input_tokens": count, "output_tokens": output.shape[1] - count},
        }

    def release(self):
        self.model = self.processor = self.kind = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def close(self):
        self.release()


def make_backend(config):
    return HuggingFaceBackend(config) if config.backend == "huggingface" else HTTPBackend(config)
