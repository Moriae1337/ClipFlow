"""Prepare project masks for frame-based animation rendering."""

from collections.abc import Iterable
from fractions import Fraction

import numpy as np

from clipflow.application.editing.mask_registry import MaskRegistryStore
from clipflow.contracts.mask_track import MaskTrack
from clipflow.segmentation.revisions import MaskRevision
from clipflow.segmentation.storage import MaskStorage


def resolve_mask_tracks(registry: MaskRegistryStore, requested_masks: Iterable[str]) -> dict[str, MaskTrack]:
    """Bind all effect names from one consistent snapshot before rendering."""
    masks = {mask.id: mask for mask in registry.list_masks()}
    tracks = {}
    for name in dict.fromkeys(requested_masks):
        if name not in masks:
            raise ValueError(f"Unknown project mask: {name}")
        tracks[name] = masks[name].resolve()
    return tracks


def prepare_mask_tracks(
    storage: MaskStorage,
    tracks: dict[str, MaskTrack],
    *,
    source_id: str,
    width: int,
    height: int,
    fps: Fraction,
    total_frames: int,
) -> dict[str, MaskRevision]:
    """Validate all output placements before loading each unique archive once."""
    for track in tracks.values():
        track.validate_compatibility(
            source_id=source_id, width=width, height=height, fps=fps, total_frames=total_frames
        )
    loaded = {track: storage.load(track) for track in set(tracks.values())}
    return {name: loaded[track] for name, track in tracks.items()}


def masks_at_frame(
    tracks: dict[str, MaskTrack], prepared: dict[str, MaskRevision], frame: int
) -> dict[str, np.ndarray | None]:
    """Resolve output frame coverage, reserving None for known inactive tracks."""
    result = {}
    for name, track in tracks.items():
        if name not in prepared:
            raise ValueError(f"Missing mask track: {name}")
        if track.start_frame <= frame < track.start_frame + track.frame_count:
            result[name] = prepared[name].masks[track.frame_at(frame)]
        else:
            result[name] = None
    return result
