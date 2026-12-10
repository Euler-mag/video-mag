"""Dataset adapters for Video Mag ML training pipelines."""

from .base import DatasetAdapter, VideoSample
from .mendeley_rotor import DEFAULT_MENDELEY_DIR, MendeleyRotorDataset

__all__ = [
    "DatasetAdapter",
    "VideoSample",
    "DEFAULT_MENDELEY_DIR",
    "MendeleyRotorDataset",
]
