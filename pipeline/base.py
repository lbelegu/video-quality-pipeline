"""Abstract base class for all quality analysis modules."""

from abc import ABC, abstractmethod
from typing import Any


class QualityAnalyzer(ABC):
    """
    Base class that all quality modules inherit from.
    Ensures a uniform interface for the pipeline orchestrator.
    """

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def analyze(self, video_path: str, **kwargs) -> dict[str, Any]:
        """
        Run quality analysis on the given video.

        Args:
            video_path: Path to the video file.
            **kwargs: Additional arguments (e.g., reference_path for full-ref mode).

        Returns:
            A dictionary containing:
                - "metrics": dict of computed metric values
                - "flags": list of string anomaly flags
                - "review_payload": dict of items requiring review (optional)
        """
        ...
