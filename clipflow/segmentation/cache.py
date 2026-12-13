"""Reuse verified SAM tracks for identical prepared shots and prompts."""

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import cv2

from clipflow.contracts.mask_track import MaskTrack
from clipflow.infrastructure.data_paths import cache_root
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.infrastructure.model_paths import model_directory
from clipflow.segmentation.revisions import MaskRevision
from clipflow.segmentation.sam2_backend import MODELS, Points, SamSegmenter, _preset
from clipflow.segmentation.sam2_video import SamVideoTracker
from clipflow.segmentation.storage import MaskStorage


@dataclass(frozen=True)
class SegmentationRequest:
    """Describe one output placement and a shot-local seed in source pixels."""

    source_id: str
    start_frame: int
    fps: Fraction
    seed_frame: int
    box: tuple[float, float, float, float]
    positive: Points = ()
    negative: Points = ()
    image_model: str = "balanced"
    video_model: str = "fast"

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id:
            raise ValueError("Expected a source ID.")
        if not isinstance(self.fps, Fraction) or self.fps <= 0:
            raise ValueError("Expected a positive frame rate as a Fraction.")
        if any(type(i) is not int or i < 0 for i in (self.start_frame, self.seed_frame)):
            raise ValueError("Expected nonnegative integer frame indices.")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frames(directory: Path) -> list[Path]:
    """Match SAM's numeric JPEG order and reject ambiguous indices."""
    files = [p for p in directory.iterdir() if p.suffix in (".jpg", ".jpeg", ".JPG", ".JPEG")]
    if not files or len({int(p.stem) for p in files}) != len(files):
        raise ValueError("Expected uniquely numbered JPEG frames.")
    return sorted(files, key=lambda p: int(p.stem))


def _key(files: list[Path], request: SegmentationRequest) -> str:
    if request.seed_frame >= len(files):
        raise ValueError("Seed frame outside shot.")
    root = model_directory(os.environ.get("CLIPFLOW_SAM_DIR"), Path(".clipflow-models/segmentation"))
    presets = [_preset(model) for model in (request.image_model, request.video_model)]
    # Balanced and Fast normally share one checkpoint. Read it only once per key.
    weights = {name: _sha256(root / MODELS[name][1]) for name in {p[0] for p in presets}}
    params = asdict(request)
    params["fps"] = [request.fps.numerator, request.fps.denominator]
    return digest_json(
        {
            "algorithm": "sam2.1-bidirectional-v1",
            "request": params,
            "presets": presets,
            "weights": weights,
            "frames": [_sha256(p) for p in files],
        }
    )


class MaskCache:
    """Index requests separately from durable project mask archives."""

    def __init__(self, root: Path):
        self.storage = MaskStorage(root)
        shared = cache_root()
        self.index = (
            shared / "masks" / digest_json(str(self.storage.root.resolve()))
            if shared
            else self.storage.root / "masks" / "requests"
        )

    def get_or_create(self, frames: Path, request: SegmentationRequest) -> tuple[MaskTrack, bool]:
        """Return the project track and whether it was verified without inference.

        :param frames: Stable directory of numerically ordered JPEG frames.
        :raises ValueError: If an existing index or mask fails verification.
        """
        files = _frames(frames)
        key = _key(files, request)
        entry = self.index / f"{key}.json"
        try:
            raw = entry.read_text(encoding="utf-8")
        except FileNotFoundError:
            pass
        else:
            record = json.loads(raw)
            if not isinstance(record, dict) or record.get("key") != key:
                raise ValueError("Mask request key mismatch.")
            track = MaskTrack.model_validate(record.get("track"))
            if record.get("checksum") != digest_json([key, track.model_dump()]):
                raise ValueError("Mask index checksum mismatch.")
            try:
                self.storage.load(track)
            except FileNotFoundError:
                pass
            else:
                return track, True

        revision = self._segment(frames, files[request.seed_frame], request)
        if _key(_frames(frames), request) != key:
            raise RuntimeError("Segmentation inputs changed during tracking.")
        track = self.storage.save(
            revision, source_id=request.source_id, start_frame=request.start_frame, fps=request.fps
        )
        data = track.model_dump()
        write_json_atomic(entry, {"key": key, "track": data, "checksum": digest_json([key, data])})
        return track, False

    @staticmethod
    def _segment(frames: Path, seed_path: Path, request: SegmentationRequest) -> MaskRevision:
        frame = cv2.imread(str(seed_path))
        if frame is None:
            raise ValueError("Cannot decode seed frame.")
        seed = SamSegmenter(request.image_model).segment(
            frame, request.box, positive=request.positive, negative=request.negative
        )
        tracker = SamVideoTracker(request.video_model)
        sequence = tracker.track(str(frames), seed, start_frame=request.seed_frame)
        return MaskRevision(tuple(mask for _, mask in sequence))
