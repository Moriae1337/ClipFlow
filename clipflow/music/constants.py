"""Settings for measured audio analysis and model-guided musical timing."""

PROMPT_VERSION = "music-character-v1"
PREPROCESSING = "ffmpeg-pcm-s16le-mono-16000-v1"
MIN_CUT_DURATION = 0.35
MIN_FINAL_DURATION = 0.8
TIMING_EPSILON = 1e-9
FALLBACK_BPM = 120.0
ONSET_ACCENT_WEIGHT = 0.6
BASS_ACCENT_WEIGHT = 0.4
DOWNBEAT_ACCENT_THRESHOLD = 0.80
DEFAULT_WINDOW_SECONDS = 20.0
DEFAULT_SAMPLE_RATE = 22050
ANALYSIS_HOP_LENGTH = 512
BASS_MIN_HZ = 20
BASS_MAX_HZ = 150
BASS_MEL_BANDS = 8
PHRASE_DROP_DB = 3.0  # energy fall from the bar before a bar start to the bar after it that ends a phrase
BAR_CONFIDENCE = 0.10  # share by which the best bar phase's mean accent must beat the runner-up
STRONG_BEAT_SHARE = 0.25  # strongest share of beats an edit may end on when the bars are unsure
END_WINDOW_SECONDS = 1.5  # how far plan_song may move an edit's end
