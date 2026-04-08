"""Frame sampling utility for extracting frames from video files."""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class FrameSampler:
    """
    Extracts frames from a video file using a configurable sampling strategy.
    Currently supports uniform temporal sampling (every Nth frame).
    """

    def __init__(self, config: dict):
        sampling_cfg = config.get("sampling", {})
        self.strategy = sampling_cfg.get("strategy", "uniform")
        self.frame_interval = sampling_cfg.get("frame_interval", 30)

    def extract_frames(self, video_path: str) -> list[tuple[int, np.ndarray]]:
        """
        Extract sampled frames from a video.

        Args:
            video_path: Path to the video file.

        Returns:
            List of (frame_index, frame_bgr) tuples.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        frames = []
        frame_idx = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            f"Sampling '{video_path}' — {total_frames} frames, "
            f"{fps:.1f} fps, strategy={self.strategy}, interval={self.frame_interval}"
        )

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if self.strategy == "uniform":
                if frame_idx % self.frame_interval == 0:
                    frames.append((frame_idx, frame))
            else:
                # Default fallback: uniform
                if frame_idx % self.frame_interval == 0:
                    frames.append((frame_idx, frame))

            frame_idx += 1

        cap.release()
        logger.info(f"Extracted {len(frames)} frames from {frame_idx} total")
        return frames

    def get_video_metadata(self, video_path: str) -> dict:
        """Extract basic metadata from a video file."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video file: {video_path}")

        metadata = {
            "filename": video_path.split("/")[-1],
            "resolution": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
            "frame_rate": round(cap.get(cv2.CAP_PROP_FPS), 2),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration_seconds": round(
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / max(cap.get(cv2.CAP_PROP_FPS), 1), 2
            ),
            "codec": self._fourcc_to_str(int(cap.get(cv2.CAP_PROP_FOURCC))),
        }
        cap.release()
        return metadata

    @staticmethod
    def _fourcc_to_str(fourcc: int) -> str:
        """Convert a FourCC integer to a readable string."""
        return "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
