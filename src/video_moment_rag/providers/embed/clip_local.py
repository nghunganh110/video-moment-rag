"""Local CLIP encoder with a shared normalized space for images and text."""
from __future__ import annotations

import io
import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .base import EmbedConfig, EmbedUnavailable, empty, normalize

if TYPE_CHECKING:
    from PIL import Image

_lock = threading.Lock()


class ClipEncoder:
    def __init__(self, path: Path, device: str) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._model = CLIPModel.from_pretrained(path, local_files_only=True).to(device).eval()
        self._processor = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
        self.device = device
        self.dim = self._model.config.projection_dim

    def images(self, images: list[Image.Image]) -> np.ndarray:
        if not images:
            return empty(self.dim)
        batches = []
        with _lock, self._torch.inference_mode():
            for start in range(0, len(images), 32):
                inputs = self._processor(images=images[start:start + 32], return_tensors="pt")
                pixels = inputs["pixel_values"].to(self.device)
                features = self._model.visual_projection(self._model.vision_model(pixel_values=pixels).pooler_output)
                batches.append(features.cpu().float().numpy())
        return normalize(np.concatenate(batches))

    def texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return empty(self.dim)
        with _lock, self._torch.inference_mode():
            inputs = self._processor(
                text=texts, padding=True, truncation=True,
                max_length=self._model.config.text_config.max_position_embeddings, return_tensors="pt",
            ).to(self.device)
            encoded = self._model.text_model(
                input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
            )
            return normalize(self._model.text_projection(encoded.pooler_output).cpu().float().numpy())


@lru_cache
def load_clip(name: str, *, device: str | None = None, local_files_only: bool = False) -> ClipEncoder:
    """Resolve a vanilla CLIP or a Sentence Transformers CLIP checkpoint."""
    try:
        import torch
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise EmbedUnavailable(
            "Install requirements-clip.txt to run local CLIP, or configure EMBED_SERVICE_URL."
        ) from exc

    checkpoint = Path(name).expanduser()
    if not checkpoint.is_dir():
        repo_id = name if "/" in name else f"sentence-transformers/{name}"
        checkpoint = Path(snapshot_download(
            repo_id, local_files_only=local_files_only,
            allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"],
        ))
    modules = checkpoint / "modules.json"
    if modules.is_file():
        specs = json.loads(modules.read_text(encoding="utf-8"))
        module = next((spec for spec in specs if spec["type"].rsplit(".", 1)[-1] == "CLIPModel"), None)
        if module is None:
            raise ValueError(f"No CLIP module in {modules}")
        checkpoint = checkpoint / module["path"]
    return ClipEncoder(checkpoint, device or ("cuda" if torch.cuda.is_available() else "cpu"))


def model_dim(name: str) -> int:
    return int(load_clip(name).dim)


def embed_images(jpegs: list[bytes], cfg: EmbedConfig) -> np.ndarray:
    """Encode in-memory JPEGs into L2-normalized CLIP vectors."""
    from PIL import Image

    encoder = load_clip(cfg.model)
    images = []
    try:
        for jpeg in jpegs:
            with Image.open(io.BytesIO(jpeg)) as image:
                images.append(image.convert("RGB"))
        return encoder.images(images)
    finally:
        for image in images:
            image.close()


def embed_text(text: str, cfg: EmbedConfig) -> np.ndarray:
    return load_clip(cfg.model).texts([text])[0]
