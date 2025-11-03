"""In-memory vector index with persistence helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import json

import numpy as np


@dataclass
class FrameMetadata:
    """Metadata associated with a frame embedding."""

    video_path: str
    timestamp: float
    frame_index: int
    score: float | None = None


class FrameIndex:
    """Simple dense vector index built on top of NumPy."""

    def __init__(self, dimension: int | None = None) -> None:
        self.dimension = dimension
        self._vectors: np.ndarray | None = None
        self._metadata: List[FrameMetadata] = []

    @property
    def vectors(self) -> np.ndarray:
        if self._vectors is None:
            return np.empty((0, self.dimension or 0), dtype=np.float32)
        return self._vectors

    @property
    def metadata(self) -> Sequence[FrameMetadata]:
        return self._metadata

    def __len__(self) -> int:  # pragma: no cover - simple delegation
        return len(self._metadata)

    def add_batch(
        self,
        vectors: np.ndarray,
        metadata: Iterable[FrameMetadata],
    ) -> None:
        """Add a batch of vectors with metadata to the index."""

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("vectors must be a 2D array")

        if self.dimension is None:
            self.dimension = vectors.shape[1]
        elif self.dimension != vectors.shape[1]:
            raise ValueError(
                f"Vector dimension mismatch: expected {self.dimension}, got {vectors.shape[1]}"
            )

        metadata_list = list(metadata)
        if len(metadata_list) != vectors.shape[0]:
            raise ValueError("vectors and metadata must have the same length")

        if self._vectors is None:
            self._vectors = vectors
        else:
            self._vectors = np.vstack([self._vectors, vectors])

        self._metadata.extend(metadata_list)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[FrameMetadata]:
        """Search for the top-k nearest vectors using cosine similarity."""

        if self._vectors is None or not len(self._metadata):
            return []

        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError("query_vector must be a 1D array")
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"Query dimension mismatch: expected {self.dimension}, got {query.shape[0]}"
            )

        sims = self._vectors @ query
        top_indices = np.argsort(sims)[::-1][:top_k]

        results: List[FrameMetadata] = []
        for idx in top_indices:
            meta = self._metadata[int(idx)]
            results.append(FrameMetadata(meta.video_path, meta.timestamp, meta.frame_index, float(sims[int(idx)])))
        return results

    def save(self, target: Path) -> None:
        """Persist the index to ``target`` (a directory)."""

        target = Path(target)
        target.mkdir(parents=True, exist_ok=True)

        vectors_path = target / "vectors.npy"
        metadata_path = target / "metadata.json"

        np.save(vectors_path, self.vectors)
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump([meta.__dict__ for meta in self._metadata], handle, indent=2)

    @classmethod
    def load(cls, source: Path) -> "FrameIndex":
        """Load an index from ``source`` (a directory)."""

        source = Path(source)
        vectors_path = source / "vectors.npy"
        metadata_path = source / "metadata.json"

        if not vectors_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("Index files not found. Run the scan step first.")

        vectors = np.load(vectors_path)
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata_raw = json.load(handle)

        if vectors.ndim == 1:
            dimension = int(vectors.shape[0]) if vectors.size else None
            vectors = vectors.reshape(-1, vectors.shape[0]) if vectors.size else vectors.reshape(0, 0)
        else:
            dimension = vectors.shape[1] if vectors.size else None

        index = cls(dimension=dimension)
        index._vectors = vectors.astype(np.float32)
        index._metadata = [FrameMetadata(**item) for item in metadata_raw]
        return index


__all__ = ["FrameMetadata", "FrameIndex"]
