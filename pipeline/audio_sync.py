"""Module III: Audio Sync Verification via cross-correlation."""

import subprocess
import tempfile
import os
import numpy as np
import cv2
import logging
from typing import Any
from scipy.signal import find_peaks, correlate

from .base import QualityAnalyzer

logger = logging.getLogger(__name__)


class AudioSyncAnalyzer(QualityAnalyzer):
    """
    Verifies audio-video synchronization by detecting transients in the audio
    track and correlating them with visual motion events via cross-correlation.
    Measures offset at multiple points to distinguish fixed offset from drift.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        cfg = config.get("audio_sync", {})
        self.sync_threshold_ms = cfg.get("sync_threshold_ms", 40)
        self.transient_threshold = cfg.get("transient_amplitude_threshold", 0.7)
        self.min_peak_distance_ms = cfg.get("min_peak_distance_ms", 200)

    def _extract_audio(self, video_path: str, output_path: str) -> bool:
        """Extract raw audio from video using FFmpeg."""
        try:
            cmd = [
                "ffmpeg", "-y", "-i", video_path,
                "-vn",                          # no video
                "-acodec", "pcm_s16le",         # raw PCM
                "-ar", "16000",                 # 16kHz sample rate
                "-ac", "1",                     # mono
                output_path,
            ]
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            logger.error(f"FFmpeg audio extraction failed: {e}")
            return False

    def _load_audio_pcm(self, wav_path: str) -> tuple[np.ndarray, int]:
        """Load raw PCM audio from a WAV file."""
        import wave
        with wave.open(wav_path, "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
            # Normalize to [-1, 1]
            audio = audio / max(np.max(np.abs(audio)), 1e-6)
        return audio, sample_rate

    def _detect_audio_transients(self, audio: np.ndarray, sample_rate: int) -> list[float]:
        """
        Detect transient peaks in audio signal.

        Returns:
            List of timestamps (in seconds) where transients occur.
        """
        # Compute amplitude envelope
        window_size = int(sample_rate * 0.01)  # 10ms window
        envelope = np.array([
            np.max(np.abs(audio[i:i + window_size]))
            for i in range(0, len(audio) - window_size, window_size)
        ])

        min_distance = int((self.min_peak_distance_ms / 1000.0) * (sample_rate / window_size))
        min_distance = max(min_distance, 1)

        peaks, _ = find_peaks(
            envelope,
            height=self.transient_threshold,
            distance=min_distance,
        )

        timestamps = [(p * window_size / sample_rate) for p in peaks]
        logger.info(f"Detected {len(timestamps)} audio transients")
        return timestamps

    def _detect_visual_events(self, video_path: str) -> list[float]:
        """
        Detect sudden visual motion events by frame differencing.

        Returns:
            List of timestamps (in seconds) where visual transients occur.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        prev_gray = None
        motion_scores = []
        frame_times = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (320, 240))  # downscale for speed

            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                score = float(np.mean(diff))
                motion_scores.append(score)
                frame_times.append(frame_idx / max(fps, 1))

            prev_gray = gray
            frame_idx += 1

        cap.release()

        if not motion_scores:
            return []

        # Find peaks in motion signal
        motion = np.array(motion_scores)
        threshold = np.mean(motion) + 2 * np.std(motion)
        min_dist = max(int(fps * self.min_peak_distance_ms / 1000), 1)

        peaks, _ = find_peaks(motion, height=threshold, distance=min_dist)
        timestamps = [frame_times[p] for p in peaks]
        logger.info(f"Detected {len(timestamps)} visual motion events")
        return timestamps

    def _compute_offset(self, audio_times: list[float], visual_times: list[float]) -> list[float]:
        """
        Compute temporal offsets between matched audio and visual events.

        Returns:
            List of offset values in milliseconds (audio_time - visual_time).
        """
        if not audio_times or not visual_times:
            return []

        offsets = []
        for v_time in visual_times:
            # Find the closest audio transient
            closest_idx = int(np.argmin(np.abs(np.array(audio_times) - v_time)))
            offset_ms = (audio_times[closest_idx] - v_time) * 1000.0
            # Only count if the match is reasonably close (< 500ms)
            if abs(offset_ms) < 500:
                offsets.append(round(offset_ms, 1))

        return offsets

    def analyze(self, video_path: str, **kwargs) -> dict[str, Any]:
        flags = []

        # Extract audio to temp WAV
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        try:
            if not self._extract_audio(video_path, wav_path):
                logger.warning("Could not extract audio — file may have no audio track")
                return {
                    "metrics": {"offsets_ms": [], "max_drift_ms": None, "drift_type": "unknown"},
                    "flags": ["AUDIO_EXTRACTION_FAILED"],
                    "review_payload": {},
                }

            audio, sample_rate = self._load_audio_pcm(wav_path)
            audio_transients = self._detect_audio_transients(audio, sample_rate)
            visual_events = self._detect_visual_events(video_path)

            if not audio_transients or not visual_events:
                return {
                    "metrics": {"offsets_ms": [], "max_drift_ms": None, "drift_type": "unknown"},
                    "flags": ["SYNC_UNVERIFIABLE"],
                    "review_payload": {},
                }

            offsets = self._compute_offset(audio_transients, visual_events)

            if not offsets:
                return {
                    "metrics": {"offsets_ms": [], "max_drift_ms": None, "drift_type": "unknown"},
                    "flags": ["SYNC_UNVERIFIABLE"],
                    "review_payload": {},
                }

            max_drift = max(abs(o) for o in offsets)

            # Determine drift type: fixed vs. progressive
            if len(offsets) >= 2:
                drift_range = max(offsets) - min(offsets)
                drift_type = "progressive" if drift_range > 20 else "fixed"
            else:
                drift_type = "fixed"

            if max_drift > self.sync_threshold_ms:
                flags.append("AUDIO_DRIFT")

            logger.info(
                f"Audio sync analysis complete — offsets={offsets}, "
                f"max_drift={max_drift:.1f}ms, type={drift_type}, flags={flags}"
            )

            return {
                "metrics": {
                    "offsets_ms": offsets,
                    "max_drift_ms": round(max_drift, 1),
                    "drift_type": drift_type,
                },
                "flags": flags,
                "review_payload": {},
            }

        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)
