"""Module I: Lighting Variability & Labeling Analysis."""

import cv2
import numpy as np
import logging
from typing import Any

from .base import QualityAnalyzer
from .sampler import FrameSampler
from .llm_mock import mock_vlm_label

logger = logging.getLogger(__name__)


class LightingAnalyzer(QualityAnalyzer):
    """
    Analyzes lighting quality using HSV V-channel histogram analysis.
    Detects under/over-exposure and temporal lighting instability.
    High-variance frames are sent to a (mock) VLM for descriptive labeling.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get("lighting", {})
        self.underexp_pixel_pct = cfg.get("underexposure_pixel_pct", 0.30)
        self.underexp_hist_bin = cfg.get("underexposure_hist_bin", 0.10)
        self.overexp_pixel_pct = cfg.get("overexposure_pixel_pct", 0.30)
        self.overexp_hist_bin = cfg.get("overexposure_hist_bin", 0.10)
        self.stability_cv_threshold = cfg.get("stability_cv_threshold", 0.15)
        self.high_variance_sigma = cfg.get("high_variance_sigma", 2.0)

    def analyze(self, video_path: str, **kwargs) -> dict[str, Any]:
        sampler = FrameSampler(self.config)
        frames = sampler.extract_frames(video_path)

        if not frames:
            return {
                "metrics": {"avg_luminance": None, "luminance_stability_cv": None,
                            "underexposed_frame_pct": None, "overexposed_frame_pct": None},
                "flags": ["NO_FRAMES_EXTRACTED"],
                "review_payload": {"flagged_frames": [], "llm_labels": []},
            }

        luminances = []
        underexposed_count = 0
        overexposed_count = 0
        flags = []
        flagged_frames = []
        llm_labels = []

        for frame_idx, frame_bgr in frames:
            # Convert to HSV and extract V channel
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            v_channel = hsv[:, :, 2]
            mean_lum = float(np.mean(v_channel))
            luminances.append(mean_lum)

            total_pixels = v_channel.size

            # Under-exposure check: % of pixels in bottom N% of histogram
            low_threshold = int(255 * self.underexp_hist_bin)
            low_pixel_pct = float(np.sum(v_channel < low_threshold)) / total_pixels
            if low_pixel_pct > self.underexp_pixel_pct:
                underexposed_count += 1

            # Over-exposure check: % of pixels in top N% of histogram
            high_threshold = int(255 * (1.0 - self.overexp_hist_bin))
            high_pixel_pct = float(np.sum(v_channel > high_threshold)) / total_pixels
            if high_pixel_pct > self.overexp_pixel_pct:
                overexposed_count += 1

        total_sampled = len(frames)
        avg_luminance = float(np.mean(luminances))
        underexposed_frame_pct = round(underexposed_count / total_sampled, 4)
        overexposed_frame_pct = round(overexposed_count / total_sampled, 4)

        # Temporal stability: coefficient of variation of luminance across frames
        luminance_std = float(np.std(luminances))
        luminance_cv = luminance_std / max(avg_luminance, 1e-6)

        # Flag generation
        if underexposed_frame_pct > 0.20:
            flags.append("LOW_LIGHT")
        if overexposed_frame_pct > 0.20:
            flags.append("OVEREXPOSED")
        if luminance_cv > self.stability_cv_threshold:
            flags.append("UNSTABLE_LIGHTING")

        # High-variance frame detection for LLM review
        lum_array = np.array(luminances)
        global_mean = np.mean(lum_array)
        global_std = np.std(lum_array)

        for i, (frame_idx, frame_bgr) in enumerate(frames):
            if global_std > 0 and abs(luminances[i] - global_mean) > self.high_variance_sigma * global_std:
                flagged_frames.append(f"frame_{frame_idx:06d}.png")
                llm_labels.append(mock_vlm_label(frame_bgr, frame_idx))

        # If no high-variance frames but we have flags, send a representative frame
        if not llm_labels and flags:
            # Send the darkest or brightest frame for labeling
            extreme_idx = int(np.argmin(luminances)) if "LOW_LIGHT" in flags else int(np.argmax(luminances))
            f_idx, f_bgr = frames[extreme_idx]
            flagged_frames.append(f"frame_{f_idx:06d}.png")
            llm_labels.append(mock_vlm_label(f_bgr, f_idx))

        logger.info(
            f"Lighting analysis complete — avg_lum={avg_luminance:.1f}, "
            f"cv={luminance_cv:.3f}, flags={flags}"
        )

        return {
            "metrics": {
                "avg_luminance": round(avg_luminance, 2),
                "luminance_stability_cv": round(luminance_cv, 4),
                "underexposed_frame_pct": underexposed_frame_pct,
                "overexposed_frame_pct": overexposed_frame_pct,
            },
            "flags": flags,
            "review_payload": {
                "flagged_frames": flagged_frames,
                "llm_labels": llm_labels,
            },
        }
