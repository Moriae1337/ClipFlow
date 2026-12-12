"""Visual focus, scene card settings and video analysis constants."""

# Scene-card image defaults shared by decoding and cache identity.
SCENE_CARD_WIDTH = 768
SCENE_CARD_HEIGHT = 256
SCENE_CARD_JPEG_QUALITY = 82
DESCRIPTION_FRAME_LIMIT = 12
MIN_DESCRIPTION_FRAMES = 3
MAX_DESCRIPTION_FRAMES = 24
FRAME_LIMIT_ERROR = f"Frame limit must be between {MIN_DESCRIPTION_FRAMES} and {MAX_DESCRIPTION_FRAMES}"


def valid_frame_limit(max_frames: int) -> bool:
    """Check the shared frame count bounds for a description card."""
    return MIN_DESCRIPTION_FRAMES <= max_frames <= MAX_DESCRIPTION_FRAMES

# Versioned settings for source-frame focus evidence.
VERSION = 1
FRAME_SIZE = (160, 120)
FALLBACK_FPS = 30.0

# Frame tolerances and candidate anchors
FRAME_TICK_TOLERANCE = 1e-6
SCENE_ANCHOR_MARGIN_SECONDS = 0.12

# Cut detection and persistent shot boundary thresholds
CUT_SIDE_FRAMES = 3
CUT_WINDOW_FRAMES = 2 * CUT_SIDE_FRAMES
PIXEL_CHANGE_SCALE = 50.0

# Refinement pass thresholds and context sizes
JUMP_THRESHOLD = 0.27
PERSISTENT_CHANGE_THRESHOLD = 0.35
STABLE_SIDE_THRESHOLD = 0.15
SOURCE_FRAME_TOLERANCE = 1e-4
EDGE_CONTEXT_SECONDS = 0.2
EDGE_THUMBNAIL_SIZE = (64, 36)
MOTION_PROXY_SIZE = (160, 120)
SOURCE_SHIFT_TOLERANCE = 1e-3
NEARBY_SCENE_SECONDS = 5.0
PEAK_WINDOW_FRACTION = 0.55

# Analysis and candidate segmentation defaults
MIN_CANDIDATE_DURATION: float = 0.3
DEFAULT_ADAPTIVE_THRESHOLD: float = 3.0
SHARPNESS_PROXY_SCALE_FACTOR: float = 200.0
OPTICAL_FLOW_BASE_SPEED: float = 8.0


def visual_focus_settings() -> dict:
    """Describe the scoring implementation and numerical backends for cache identity."""
    import cv2
    import numpy as np

    return {
        "version": VERSION,
        "frame_size": FRAME_SIZE,
        "fallback_fps": FALLBACK_FPS,
        "frame_rounding": "python-round",
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }
