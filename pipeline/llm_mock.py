"""
Mock LLM integration for lighting label generation.

In production, this module would call a Vision-Language Model API (e.g., GPT-4o,
Gemini Vision) with the extracted frame and a structured prompt. For this PoC,
we simulate the response using luminance-based heuristics to demonstrate the
review_payload schema.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


def mock_vlm_label(frame_bgr: np.ndarray, frame_index: int) -> dict:
    """
    Simulate a Vision-Language Model labeling call.

    In production, this would:
        1. Encode the frame as base64
        2. POST to a VLM API with a structured prompt:
           "Classify the lighting condition in this video frame. Respond with
            a JSON object: {label: str, confidence: float}. Labels should be
            one of: 'well-balanced diffuse', 'harsh side-lighting',
            'backlit silhouette', 'overexposed wash', 'low-key dramatic',
            'mixed artificial/natural'."
        3. Parse and return the structured response

    For this PoC, we approximate using luminance statistics.

    Args:
        frame_bgr: The BGR frame as a numpy array.
        frame_index: The frame index in the video.

    Returns:
        dict with keys: frame, label, confidence
    """
    import cv2

    # Convert to HSV and extract V channel
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]

    mean_luminance = float(np.mean(v_channel))
    std_luminance = float(np.std(v_channel))

    # Heuristic label assignment based on luminance statistics
    if mean_luminance < 50:
        label = "low-key dramatic"
        confidence = 0.82
    elif mean_luminance < 80 and std_luminance > 60:
        label = "backlit silhouette"
        confidence = 0.75
    elif mean_luminance > 200:
        label = "overexposed wash"
        confidence = 0.88
    elif std_luminance > 70:
        label = "harsh side-lighting"
        confidence = 0.79
    elif mean_luminance > 150 and std_luminance < 30:
        label = "well-balanced diffuse"
        confidence = 0.91
    else:
        label = "mixed artificial/natural"
        confidence = 0.65

    logger.info(f"Mock VLM label for frame {frame_index}: '{label}' (conf={confidence})")

    return {
        "frame": f"frame_{frame_index:06d}.png",
        "label": label,
        "confidence": confidence,
    }
