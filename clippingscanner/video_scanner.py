"""Utilities for iterating video frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Iterable, List, Optional

import cv2


@dataclass
class FrameSample:
    """Represents a sampled frame from a video."""

    video_path: Path
    frame_index: int
    timestamp: float
    image: "cv2.Mat"


def iter_video_frames(
    video_path: Path,
    *,
    frame_interval: float = 1.0,
    start_time: float = 0.0,
    end_time: Optional[float] = None,
) -> Generator[FrameSample, None, None]:
    """Yield frames from ``video_path`` every ``frame_interval`` seconds.

    Args:
        video_path: Path to the input video.
        frame_interval: Number of seconds between two sampled frames.
        start_time: Optional offset (in seconds) from which to start sampling.
        end_time: Optional upper bound (in seconds). ``None`` means until EOF.

    Yields:
        :class:`FrameSample` objects describing the sampled frames.

    Raises:
        FileNotFoundError: If the provided path does not exist.
        RuntimeError: If OpenCV cannot open the video.
    """

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        fps = 25.0

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frame_interval = max(frame_interval, 1.0 / fps)
    frame_stride = max(int(round(frame_interval * fps)), 1)

    start_frame = int(start_time * fps)
    end_frame = int(end_time * fps) if end_time is not None else total_frames

    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_index = start_frame
    while frame_index < end_frame:
        success, frame = capture.read()
        if not success:
            break

        timestamp = frame_index / fps if fps else 0.0
        yield FrameSample(
            video_path=video_path,
            frame_index=frame_index,
            timestamp=timestamp,
            image=frame,
        )

        frame_index += frame_stride
        if frame_stride > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    capture.release()


def discover_videos(directory: Path, extensions: Optional[Iterable[str]] = None) -> List[Path]:
    """Discover all video files inside ``directory``.

    Args:
        directory: Folder to search in.
        extensions: Optional iterable of file extensions to include. Each
            extension may start with a dot (e.g. ``.mp4``) or be bare (``mp4``).
            If ``None`` the function defaults to a set of common formats.

    Returns:
        A list of ``Path`` objects pointing to the discovered videos.
    """

    if extensions is None:
        extensions = {
            "mp4",
            "mov",
            "avi",
            "mkv",
            "webm",
            "flv",
            "wmv",
        }
    else:
        extensions = {ext.lower().lstrip(".") for ext in extensions}

    directory = Path(directory)
    videos: List[Path] = []

    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower().lstrip(".") in extensions:
            videos.append(path)

    return sorted(videos)


__all__ = ["FrameSample", "iter_video_frames", "discover_videos"]
