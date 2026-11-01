"""Optional local sherpa-onnx voice clustering on Whisper's decoded-sample clock."""

import hashlib
import json
import math
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Optional


def diarize_source(
    source: Path,
    segmentation_model: Path,
    embedding_model: Path,
    *,
    num_speakers: Optional[int] = None,
    threshold: float = 0.5,
) -> dict:
    """Run explicit local ONNX models without downloads or character-name inference.

    :returns: Source-clock turns and model-file hashes; overlapping turns remain separate.
    """
    if num_speakers is not None and (type(num_speakers) is not int or not 1 <= num_speakers <= 100):
        raise ValueError("Speaker count must be 1-100 or omitted")
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Clustering threshold must be finite and inside (0, 1]")
    models = [Path(segmentation_model).resolve(), Path(embedding_model).resolve()]
    if not all(p.is_file() for p in models):
        raise ValueError("Provide existing segmentation and embedding ONNX model files")
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in models]
    import numpy as np
    import sherpa_onnx

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(models[0])),
            num_threads=2,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(models[1]), num_threads=2),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=threshold),
        min_duration_on=0.3,
        min_duration_off=0.2,
    )
    if not config.validate():
        raise ValueError("Invalid local diarization model configuration")
    diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
    decoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            "asetpts=N/SR/TB",
            "-ar",
            str(diarizer.sample_rate),
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    ).stdout
    samples = np.frombuffer(decoded, dtype="<f4")
    if not len(samples) or not np.all(np.isfinite(samples)):
        raise ValueError("Source contains no valid decoded audio samples")
    result = diarizer.process(samples).sort_by_start_time()
    if hashes != [hashlib.sha256(p.read_bytes()).hexdigest() for p in models]:
        raise ValueError("Diarization models changed during inference")
    settings = dict(
        backend="sherpa-onnx",
        version=version("sherpa-onnx"),
        segmentation_sha256=hashes[0],
        embedding_sha256=hashes[1],
        num_speakers=num_speakers,
        threshold=threshold,
        min_duration_on=0.3,
        min_duration_off=0.2,
        sample_clock="decoded-pcm-v1",
    )
    return dict(
        method=json.dumps(settings, sort_keys=True),
        decoded_duration=len(samples) / diarizer.sample_rate,
        turns=[
            dict(start=float(r.start), end=float(r.end), speaker_id=f"voice_{r.speaker:02d}") for r in result
        ],
    )
