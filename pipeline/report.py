"""Report generator — assembles module results into the unified JSON schema."""

import json
import os
import logging
from datetime import datetime, timezone
from typing import Any

from .sampler import FrameSampler

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Assembles per-module analysis results into the unified JSON output schema.
    Computes the overall verdict based on flag severity.
    """

    # Flags that constitute a FAIL verdict
    CRITICAL_FLAGS = {
        "AUDIO_DRIFT", "COMPRESSION_DEGRADED", "COLOR_DRIFT",
    }

    # Flags that constitute a WARNING verdict
    WARNING_FLAGS = {
        "COLOR_WARNING", "LOW_LIGHT", "OVEREXPOSED", "UNSTABLE_LIGHTING",
        "SYNC_UNVERIFIABLE", "LLM_FALLBACK", "AUDIO_EXTRACTION_FAILED",
    }

    def __init__(self, config: dict):
        self.config = config
        self.pipeline_version = config.get("pipeline", {}).get("version", "1.0.0")

    def _compute_verdict(self, all_flags: list[str]) -> str:
        """Determine overall verdict from aggregated flags."""
        flag_set = set(all_flags)

        if flag_set & self.CRITICAL_FLAGS:
            return "FAIL"
        elif flag_set & self.WARNING_FLAGS:
            return "PASS_WITH_WARNINGS"
        else:
            return "PASS"

    def generate(
        self,
        video_path: str,
        asset_id: str,
        lighting_result: dict[str, Any] | None,
        color_result: dict[str, Any] | None,
        audio_result: dict[str, Any] | None,
        compression_result: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """
        Generate the unified JSON report.

        Args:
            video_path: Path to the analyzed video.
            asset_id: Unique identifier for the asset.
            lighting_result: Output from LightingAnalyzer.analyze()
            color_result: Output from ColorAnalyzer.analyze()
            audio_result: Output from AudioSyncAnalyzer.analyze()
            compression_result: Output from CompressionAnalyzer.analyze()

        Returns:
            Complete report dictionary matching the output schema.
        """
        # Gather video metadata
        sampler = FrameSampler(self.config)
        try:
            input_metadata = sampler.get_video_metadata(video_path)
        except IOError:
            input_metadata = {"filename": os.path.basename(video_path), "error": "metadata unavailable"}

        # Aggregate all flags
        all_flags = []
        for result in [lighting_result, color_result, audio_result, compression_result]:
            if result:
                all_flags.extend(result.get("flags", []))

        # Build the review payload
        review_payload = {}
        if lighting_result and lighting_result.get("review_payload"):
            rp = lighting_result["review_payload"]
            review_payload["flagged_frames"] = rp.get("flagged_frames", [])
            review_payload["llm_labels"] = rp.get("llm_labels", [])
        if color_result and color_result.get("review_payload"):
            rp = color_result["review_payload"]
            if rp.get("color_flagged_frames"):
                review_payload["color_flagged_frames"] = rp["color_flagged_frames"]

        report = {
            "pipeline_version": self.pipeline_version,
            "processing_timestamp": datetime.now(timezone.utc).isoformat(),
            "asset_id": asset_id,
            "input_metadata": input_metadata,
            "metrics": {
                "lighting": lighting_result.get("metrics", {}) if lighting_result else None,
                "color": color_result.get("metrics", {}) if color_result else None,
                "audio_sync": audio_result.get("metrics", {}) if audio_result else None,
                "compression": compression_result.get("metrics", {}) if compression_result else None,
            },
            "flags": all_flags,
            "overall_verdict": self._compute_verdict(all_flags),
            "review_payload": review_payload,
        }

        logger.info(f"Report generated — verdict: {report['overall_verdict']}, flags: {all_flags}")
        return report

    def save(self, report: dict, output_dir: str) -> str:
        """Save report as a JSON file and return the file path."""
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{report['asset_id']}_report.json"
        filepath = os.path.join(output_dir, filename)

        with open(filepath, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Report saved to {filepath}")
        return filepath
