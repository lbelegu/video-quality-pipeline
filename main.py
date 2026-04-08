#!/usr/bin/env python3
"""
Video & Capture Quality Pipeline — CLI Entry Point

Usage:
    python main.py <video_or_directory> [--config config.yaml] [--output output/] [--reference ref.mp4]

Examples:
    python main.py samples/normal.mp4 --config config.yaml
    python main.py samples/ --config config.yaml --output output/
"""

import argparse
import os
import sys
import json
import logging
import hashlib
from pathlib import Path

import yaml

from pipeline.lighting import LightingAnalyzer
from pipeline.color import ColorAnalyzer
from pipeline.audio_sync import AudioSyncAnalyzer
from pipeline.compression import CompressionAnalyzer
from pipeline.report import ReportGenerator

# Supported video extensions
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}


def setup_logging(verbose: bool = False):
    """Configure structured logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%H:%M:%S",
    )


def generate_asset_id(video_path: str) -> str:
    """Generate a short, unique asset ID from the file path."""
    name = Path(video_path).stem
    hash_suffix = hashlib.md5(video_path.encode()).hexdigest()[:6]
    return f"{name}_{hash_suffix}"


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def analyze_video(video_path: str, config: dict, reference_path: str | None = None) -> dict:
    """
    Run the full quality pipeline on a single video.

    Args:
        video_path: Path to the video to analyze.
        config: Configuration dictionary.
        reference_path: Optional path to a pristine reference video.

    Returns:
        The complete JSON report as a dictionary.
    """
    asset_id = generate_asset_id(video_path)
    logger = logging.getLogger("pipeline")
    logger.info(f"{'=' * 60}")
    logger.info(f"Analyzing: {video_path}")
    logger.info(f"Asset ID:  {asset_id}")
    logger.info(f"{'=' * 60}")

    results = {}

    # Module I: Lighting
    if config.get("lighting", {}).get("enabled", True):
        logger.info("Running Module I: Lighting Variability & Labeling")
        analyzer = LightingAnalyzer(config)
        results["lighting"] = analyzer.analyze(video_path)
    else:
        results["lighting"] = None

    # Module II: Color
    if config.get("color", {}).get("enabled", True):
        logger.info("Running Module II: Color Accuracy Check")
        analyzer = ColorAnalyzer(config)
        results["color"] = analyzer.analyze(video_path)
    else:
        results["color"] = None

    # Module III: Audio Sync
    if config.get("audio_sync", {}).get("enabled", True):
        logger.info("Running Module III: Audio Sync Verification")
        analyzer = AudioSyncAnalyzer(config)
        results["audio_sync"] = analyzer.analyze(video_path)
    else:
        results["audio_sync"] = None

    # Module IV: Compression
    if config.get("compression", {}).get("enabled", True):
        logger.info("Running Module IV: Compression Artifact Detection")
        analyzer = CompressionAnalyzer(config)
        results["compression"] = analyzer.analyze(
            video_path, reference_path=reference_path
        )
    else:
        results["compression"] = None

    # Generate report
    report_gen = ReportGenerator(config)
    report = report_gen.generate(
        video_path=video_path,
        asset_id=asset_id,
        lighting_result=results.get("lighting"),
        color_result=results.get("color"),
        audio_result=results.get("audio_sync"),
        compression_result=results.get("compression"),
    )

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Video & Capture Quality Pipeline — Analyze video/audio quality",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py samples/normal.mp4
  python main.py samples/ --config config.yaml --output output/
  python main.py samples/compressed.mp4 --reference samples/normal.mp4
        """,
    )
    parser.add_argument(
        "input", help="Path to a video file or directory of videos"
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Path to YAML config file (default: config.yaml)"
    )
    parser.add_argument(
        "--output", default="output", help="Output directory for reports (default: output/)"
    )
    parser.add_argument(
        "--reference", default=None, help="Path to pristine reference video (for full-ref compression)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose/debug logging"
    )

    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger("main")

    # Load config
    if not os.path.exists(args.config):
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)

    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    # Collect video files
    input_path = Path(args.input)
    if input_path.is_file():
        video_files = [str(input_path)]
    elif input_path.is_dir():
        video_files = sorted([
            str(p) for p in input_path.iterdir()
            if p.suffix.lower() in VIDEO_EXTENSIONS
        ])
    else:
        logger.error(f"Input path does not exist: {args.input}")
        sys.exit(1)

    if not video_files:
        logger.error(f"No video files found in: {args.input}")
        sys.exit(1)

    logger.info(f"Found {len(video_files)} video(s) to analyze")

    # Process each video
    report_gen = ReportGenerator(config)
    all_reports = []

    for video_path in video_files:
        try:
            report = analyze_video(video_path, config, args.reference)
            filepath = report_gen.save(report, args.output)
            all_reports.append(report)
            logger.info(f"✓ {report['overall_verdict']}: {video_path} → {filepath}")
        except Exception as e:
            logger.error(f"✗ Failed to analyze {video_path}: {e}", exc_info=True)

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Pipeline Complete — {len(all_reports)}/{len(video_files)} videos analyzed")
    print(f"{'=' * 60}")
    for r in all_reports:
        verdict_icon = {"PASS": "✅", "PASS_WITH_WARNINGS": "⚠️ ", "FAIL": "❌"}.get(
            r["overall_verdict"], "?"
        )
        flags_str = ", ".join(r["flags"]) if r["flags"] else "none"
        print(f"  {verdict_icon} {r['asset_id']}: {r['overall_verdict']} (flags: {flags_str})")
    print(f"\nReports saved to: {os.path.abspath(args.output)}/")


if __name__ == "__main__":
    main()
