"""Module IV: Compression Artifact Detection (full-reference & no-reference)."""

import cv2
import numpy as np
import logging
from typing import Any

from .base import QualityAnalyzer
from .sampler import FrameSampler

logger = logging.getLogger(__name__)


class CompressionAnalyzer(QualityAnalyzer):
    """
    Detects compression artifacts using a dual-mode approach:
      - Full-reference: SSIM + PSNR when a pristine source is available
      - No-reference: BRISQUE + Laplacian blockiness detection (default)
    """

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get("compression", {})
        self.mode = cfg.get("mode", "auto")
        self.reference_path = cfg.get("reference_path", None)
        self.ssim_threshold = cfg.get("ssim_threshold", 0.92)
        self.psnr_threshold = cfg.get("psnr_threshold", 30.0)
        self.blockiness_threshold = cfg.get("blockiness_threshold", 0.15)

    def _compute_ssim(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Compute SSIM between two frames using scikit-image."""
        from skimage.metrics import structural_similarity as ssim
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        # Resize to match if needed
        if gray1.shape != gray2.shape:
            gray2 = cv2.resize(gray2, (gray1.shape[1], gray1.shape[0]))
        return ssim(gray1, gray2)

    def _compute_psnr(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """Compute PSNR between two frames."""
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
        mse = np.mean((frame1.astype(np.float64) - frame2.astype(np.float64)) ** 2)
        if mse == 0:
            return float("inf")
        return float(10 * np.log10(255.0 ** 2 / mse))

    def _compute_blockiness(self, frame_bgr: np.ndarray) -> float:
        """
        Detect blockiness artifacts using Laplacian filtering.

        Looks for regular grid-aligned high-frequency edges at 8x8 macroblock
        boundaries — the signature of aggressive H.264/H.265 quantization.

        Returns:
            A blockiness index (higher = more blocking artifacts).
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Compute Laplacian (high-frequency edge detector)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        abs_lap = np.abs(laplacian)

        # Measure energy at 8-pixel grid boundaries (macroblock edges)
        boundary_energy = 0.0
        boundary_count = 0

        # Horizontal block boundaries (every 8th row)
        for y in range(7, h, 8):
            if y < h:
                boundary_energy += np.mean(abs_lap[y, :])
                boundary_count += 1

        # Vertical block boundaries (every 8th column)
        for x in range(7, w, 8):
            if x < w:
                boundary_energy += np.mean(abs_lap[:, x])
                boundary_count += 1

        avg_boundary_energy = boundary_energy / max(boundary_count, 1)

        # Non-boundary energy for normalization
        overall_energy = np.mean(abs_lap)

        # Blockiness index: ratio of boundary energy to overall energy
        blockiness = avg_boundary_energy / max(overall_energy, 1e-6)

        # Normalize to a 0–1 scale (empirical scaling)
        blockiness_normalized = min(max((blockiness - 1.0) / 2.0, 0.0), 1.0)

        return round(blockiness_normalized, 4)

    def _compute_brisque(self, frame_bgr: np.ndarray) -> float | None:
        """
        Compute BRISQUE no-reference quality score.

        Returns:
            BRISQUE score (lower = better quality), or None if unavailable.
        """
        try:
            # OpenCV contrib BRISQUE: create scorer, then compute
            brisque = cv2.quality.QualityBRISQUE_create()
            score = brisque.compute(frame_bgr)
            return float(score[0][0])
        except (AttributeError, cv2.error, Exception) as e:
            # BRISQUE requires opencv-contrib-python with quality module
            # and pre-trained model files. Fall back gracefully.
            logger.debug(f"BRISQUE not available — {e}")
            return None

    def analyze(self, video_path: str, **kwargs) -> dict[str, Any]:
        reference_path = kwargs.get("reference_path", self.reference_path)

        # Determine mode
        if self.mode == "auto":
            active_mode = "full_reference" if reference_path else "no_reference"
        else:
            active_mode = self.mode

        sampler = FrameSampler(self.config)
        frames = sampler.extract_frames(video_path)

        if not frames:
            return {
                "metrics": {"mode": active_mode, "avg_brisque_score": None,
                            "blockiness_index": None, "ssim_score": None, "psnr_db": None},
                "flags": ["NO_FRAMES_EXTRACTED"],
                "review_payload": {},
            }

        flags = []
        ssim_scores = []
        psnr_scores = []
        blockiness_scores = []
        brisque_scores = []

        if active_mode == "full_reference" and reference_path:
            # Full-reference mode: compare against pristine source
            ref_sampler = FrameSampler(self.config)
            ref_frames = ref_sampler.extract_frames(reference_path)
            ref_dict = {idx: frame for idx, frame in ref_frames}

            for frame_idx, frame_bgr in frames:
                if frame_idx in ref_dict:
                    ssim_val = self._compute_ssim(ref_dict[frame_idx], frame_bgr)
                    psnr_val = self._compute_psnr(ref_dict[frame_idx], frame_bgr)
                    ssim_scores.append(ssim_val)
                    psnr_scores.append(psnr_val)

                blockiness = self._compute_blockiness(frame_bgr)
                blockiness_scores.append(blockiness)

            avg_ssim = float(np.mean(ssim_scores)) if ssim_scores else None
            avg_psnr = float(np.mean(psnr_scores)) if psnr_scores else None

            if avg_ssim is not None and avg_ssim < self.ssim_threshold:
                flags.append("COMPRESSION_DEGRADED")
            if avg_psnr is not None and avg_psnr < self.psnr_threshold:
                if "COMPRESSION_DEGRADED" not in flags:
                    flags.append("COMPRESSION_DEGRADED")

        else:
            # No-reference mode
            avg_ssim = None
            avg_psnr = None

            for frame_idx, frame_bgr in frames:
                blockiness = self._compute_blockiness(frame_bgr)
                blockiness_scores.append(blockiness)

                brisque_val = self._compute_brisque(frame_bgr)
                if brisque_val is not None:
                    brisque_scores.append(brisque_val)

        avg_blockiness = float(np.mean(blockiness_scores)) if blockiness_scores else None
        avg_brisque = float(np.mean(brisque_scores)) if brisque_scores else None

        if avg_blockiness is not None and avg_blockiness > self.blockiness_threshold:
            if "COMPRESSION_DEGRADED" not in flags:
                flags.append("COMPRESSION_DEGRADED")

        logger.info(
            f"Compression analysis complete — mode={active_mode}, "
            f"ssim={avg_ssim}, psnr={avg_psnr}, blockiness={avg_blockiness}, "
            f"brisque={avg_brisque}, flags={flags}"
        )

        return {
            "metrics": {
                "mode": active_mode,
                "avg_brisque_score": round(avg_brisque, 2) if avg_brisque else None,
                "blockiness_index": round(avg_blockiness, 4) if avg_blockiness else None,
                "ssim_score": round(avg_ssim, 4) if avg_ssim else None,
                "psnr_db": round(avg_psnr, 2) if avg_psnr else None,
            },
            "flags": flags,
            "review_payload": {},
        }
