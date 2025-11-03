"""High-level orchestration utilities for building and querying the index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from .feature_extractor import ClipEncoder
from .index_store import FrameIndex, FrameMetadata
from .video_scanner import FrameSample, discover_videos, iter_video_frames


@dataclass
class SearchResult:
    """Search results aggregated into contiguous segments."""

    video_path: Path
    start: float
    end: float
    representative_timestamp: float
    score: float


class SearchService:
    """Coordinates scanning, indexing and querying the video corpus."""

    def __init__(
        self,
        *,
        encoder: ClipEncoder | None = None,
        index_dir: Path | str = Path("index_store"),
    ) -> None:
        self.encoder = encoder or ClipEncoder()
        self.index_dir = Path(index_dir)
        self.index = FrameIndex()

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------
    def build_index(
        self,
        video_dir: Path | str,
        *,
        frame_interval: float = 1.0,
        batch_size: int = 32,
        extensions: Iterable[str] | None = None,
        progress: bool = True,
    ) -> None:
        """Scan ``video_dir`` and build a frame index."""

        video_dir = Path(video_dir)
        videos = discover_videos(video_dir, extensions=extensions)
        if not videos:
            raise FileNotFoundError(f"No videos found in {video_dir}")

        iterator = videos
        if progress:
            iterator = tqdm(videos, desc="Scanning videos")

        for video in iterator:
            self._process_video(video, frame_interval=frame_interval, batch_size=batch_size, progress=progress)

        self.index.save(self.index_dir)

    def _process_video(
        self,
        video_path: Path,
        *,
        frame_interval: float,
        batch_size: int,
        progress: bool,
    ) -> None:
        frame_iter = iter_video_frames(video_path, frame_interval=frame_interval)

        batch_frames: List[np.ndarray] = []
        batch_metadata: List[FrameMetadata] = []

        frame_iterable: Iterable[FrameSample] = frame_iter
        if progress:
            frame_iterable = tqdm(frame_iter, desc=f"Frames {video_path.name}", leave=False)

        for sample in frame_iterable:
            batch_frames.append(sample.image[:, :, ::-1])  # Convert BGR -> RGB lazily in encoder
            batch_metadata.append(
                FrameMetadata(
                    video_path=str(sample.video_path),
                    timestamp=sample.timestamp,
                    frame_index=sample.frame_index,
                )
            )

            if len(batch_frames) >= batch_size:
                self._flush_batch(batch_frames, batch_metadata)
                batch_frames = []
                batch_metadata = []

        if batch_frames:
            self._flush_batch(batch_frames, batch_metadata)

    def _flush_batch(self, frames: List[np.ndarray], metadata: List[FrameMetadata]) -> None:
        embeddings = self.encoder.encode_images(frames)
        self.index.add_batch(embeddings, metadata)

    # ------------------------------------------------------------------
    # Search API
    # ------------------------------------------------------------------
    def load_index(self) -> None:
        self.index = FrameIndex.load(self.index_dir)

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        window: float = 1.0,
        aggregate: bool = True,
    ) -> List[SearchResult]:
        """Search for video segments matching ``query``."""

        query_vector = self.encoder.encode_text([query])
        if query_vector.size == 0:
            return []

        results = self.index.search(query_vector[0], top_k=top_k if aggregate else max(top_k * 5, top_k))
        if not aggregate:
            return [
                SearchResult(
                    video_path=Path(item.video_path),
                    start=item.timestamp,
                    end=item.timestamp,
                    representative_timestamp=item.timestamp,
                    score=item.score or 0.0,
                )
                for item in results
            ]

        return self._aggregate_results(results, window=window)[:top_k]

    def _aggregate_results(self, items: Sequence[FrameMetadata], *, window: float) -> List[SearchResult]:
        grouped: Dict[str, List[FrameMetadata]] = defaultdict(list)
        for item in items:
            grouped[item.video_path].append(item)

        aggregated: List[SearchResult] = []
        for video_path, metas in grouped.items():
            metas.sort(key=lambda m: m.timestamp)
            if not metas:
                continue

            current_start = metas[0].timestamp
            current_end = metas[0].timestamp
            best_score = metas[0].score or 0.0
            best_timestamp = metas[0].timestamp

            for meta in metas[1:]:
                if meta.timestamp - current_end <= window:
                    current_end = meta.timestamp
                    if (meta.score or 0.0) > best_score:
                        best_score = meta.score or 0.0
                        best_timestamp = meta.timestamp
                else:
                    aggregated.append(
                        SearchResult(
                            video_path=Path(video_path),
                            start=current_start,
                            end=current_end,
                            representative_timestamp=best_timestamp,
                            score=best_score,
                        )
                    )
                    current_start = current_end = meta.timestamp
                    best_score = meta.score or 0.0
                    best_timestamp = meta.timestamp

            aggregated.append(
                SearchResult(
                    video_path=Path(video_path),
                    start=current_start,
                    end=current_end,
                    representative_timestamp=best_timestamp,
                    score=best_score,
                )
            )

        aggregated.sort(key=lambda result: result.score, reverse=True)
        return aggregated


__all__ = ["SearchService", "SearchResult"]
