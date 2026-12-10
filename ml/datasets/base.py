"""Base dataset interfaces for Video Mag ML training pipelines.

New datasets (e.g., XJTU-DV converted frames) implement ``DatasetAdapter``
and yield ``VideoSample`` records consumed uniformly by ``ml.train``.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class VideoSample:
    """Metadata describing one high-speed video clip and its optional sensor ground truth."""

    sample_id: str
    dataset: str
    video_path: Path
    capture_fps: float
    condition: str
    regime_type: str  # "steady" | "ramp" | "transient"
    label: str
    part: str
    target_roi: list[float]
    reference_roi: list[float] | None = None
    sensor_path: Path | None = None
    sensor_fs_hz: float | None = None
    rpm: float | None = None
    ramp_duration_s: float | None = None
    extra: dict = field(default_factory=dict)


class DatasetAdapter(ABC):
    """Common interface for pluggable vibration video datasets."""

    name: str

    @abstractmethod
    def discover(self) -> list[VideoSample]:
        """Discover and return all valid ``VideoSample`` items in deterministic order."""
