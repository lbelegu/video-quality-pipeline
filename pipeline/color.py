"""Module II: Color Accuracy Check using CIEDE2000 Delta-E."""

import cv2
import numpy as np
import logging
from typing import Any

from .base import QualityAnalyzer
from .sampler import FrameSampler

logger = logging.getLogger(__name__)


def _ciede2000_delta_e(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """
    Compute CIEDE2000 Delta-E between two LAB color values.

    Uses the simplified formula for single-point comparison.
    For production, scikit-image's deltaE_ciede2000 would be used on arrays.

    Args:
        lab1: Reference LAB values [L, a, b]
        lab2: Sample LAB values [L, a, b]

    Returns:
        CIEDE2000 Delta-E value (float)
    """
    try:
        from skimage.color import deltaE_ciede2000
        # skimage expects (M, N, 3) arrays — reshape to (1, 1, 3)
        ref = np.array(lab1, dtype=np.float64).reshape(1, 1, 3)
        sample = np.array(lab2, dtype=np.float64).reshape(1, 1, 3)
        return float(deltaE_ciede2000(ref, sample)[0, 0])
    except ImportError:
        # Fallback to CIE76 Euclidean if skimage unavailable
        logger.warning("scikit-image not available, falling back to CIE76 Delta-E")
        return float(np.linalg.norm(np.array(lab1) - np.array(lab2)))


class ColorAnalyzer(QualityAnalyzer):
    """
    Analyzes color accuracy by converting frames to CIE LAB space and
    computing CIEDE2000 Delta-E against a reference value.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get("color", {})
        self.reference_mode = cfg.get("reference_mode", "golden_master")
        self.reference_lab = cfg.get("reference_lab", [50.0, 0.0, 0.0])
        self.delta_e_pass = cfg.get("delta_e_pass", 1.0)
        self.delta_e_warning = cfg.get("delta_e_warning", 3.0)

    def analyze(self, video_path: str, **kwargs) -> dict[str, Any]:
        sampler = FrameSampler(self.config)
        frames = sampler.extract_frames(video_path)

        if not frames:
            return {
                "metrics": {"avg_delta_e": None, "max_delta_e": None,
                            "reference_mode": self.reference_mode},
                "flags": ["NO_FRAMES_EXTRACTED"],
                "review_payload": {},
            }

        delta_e_values = []
        flagged_frames = []

        for frame_idx, frame_bgr in frames:
            # Convert BGR → LAB
            frame_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)

            # Compute average LAB values across the entire frame
            # OpenCV LAB ranges: L [0,255], a [0,255], b [0,255] (offset)
            # Convert to standard LAB: L [0,100], a [-128,127], b [-128,127]
            avg_lab_cv = np.mean(frame_lab.reshape(-1, 3), axis=0)
            avg_lab = [
                avg_lab_cv[0] * 100.0 / 255.0,       # L: scale to [0, 100]
                avg_lab_cv[1] - 128.0,                 # a: offset to [-128, 127]
                avg_lab_cv[2] - 128.0,                 # b: offset to [-128, 127]
            ]

            delta_e = _ciede2000_delta_e(self.reference_lab, avg_lab)
            delta_e_values.append(delta_e)

            # Track frames exceeding the warning threshold
            if delta_e > self.delta_e_warning:
                flagged_frames.append({
                    "frame": f"frame_{frame_idx:06d}.png",
                    "delta_e": round(delta_e, 2),
                })

        avg_delta_e = float(np.mean(delta_e_values))
        max_delta_e = float(np.max(delta_e_values))

        # Determine flags based on average Delta-E
        flags = []
        if avg_delta_e > self.delta_e_warning:
            flags.append("COLOR_DRIFT")
        elif avg_delta_e > self.delta_e_pass:
            flags.append("COLOR_WARNING")

        logger.info(
            f"Color analysis complete — avg_ΔE={avg_delta_e:.2f}, "
            f"max_ΔE={max_delta_e:.2f}, flags={flags}"
        )

        return {
            "metrics": {
                "avg_delta_e": round(avg_delta_e, 2),
                "max_delta_e": round(max_delta_e, 2),
                "reference_mode": self.reference_mode,
            },
            "flags": flags,
            "review_payload": {
                "color_flagged_frames": flagged_frames,
            },
        }
