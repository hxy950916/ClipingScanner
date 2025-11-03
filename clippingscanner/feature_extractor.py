"""CLIP-based feature extraction utilities."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import torch
from PIL import Image

try:
    import clip  # type: ignore
except ImportError as exc:  # pragma: no cover - dependency check
    raise ImportError(
        "The `clip` package is required. Install it with `pip install git+https://github.com/openai/CLIP.git`"
    ) from exc


def _ensure_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class ClipEncoder:
    """Thin wrapper around the CLIP model for encoding images and text."""

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        *,
        device: str | torch.device | None = None,
        jit: bool = False,
    ) -> None:
        self.device = _ensure_device(device)
        self.model, self.preprocess = clip.load(model_name, device=self.device, jit=jit)  # type: ignore[arg-type]
        self.model.eval()

    @torch.no_grad()
    def encode_images(self, images: Sequence[np.ndarray | Image.Image]) -> np.ndarray:
        """Encode a sequence of images into CLIP embeddings."""

        if not images:
            return np.empty((0, self.model.visual.output_dim), dtype=np.float32)

        pil_images: List[Image.Image] = []
        for image in images:
            if isinstance(image, Image.Image):
                pil_images.append(image)
            else:
                pil_images.append(Image.fromarray(image))

        tensors = torch.stack([self.preprocess(img) for img in pil_images]).to(self.device)
        features = self.model.encode_image(tensors)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_text(self, texts: Iterable[str]) -> np.ndarray:
        """Encode texts into CLIP embeddings."""

        text_list = list(texts)
        if not text_list:
            return np.empty((0, self.model.text_projection.shape[1]), dtype=np.float32)

        tokenized = clip.tokenize(text_list).to(self.device)  # type: ignore[attr-defined]
        text_features = self.model.encode_text(tokenized)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().astype(np.float32)


__all__ = ["ClipEncoder"]
