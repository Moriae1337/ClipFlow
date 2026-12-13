"""Publish named mask versions and select revisions without rewriting pixels."""

import json
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from threading import RLock

import numpy as np

from clipflow.contracts.mask_registry import MaskRegistry, MaskVersion, ProjectMask
from clipflow.contracts.mask_track import MaskTrack
from clipflow.infrastructure.json_io import canonical_json_dumps, write_json_atomic
from clipflow.segmentation.edges import MaskEdges
from clipflow.segmentation.edges import refine_edges as refine_mask_edges
from clipflow.segmentation.keys import KeyRecipe, key_mask
from clipflow.segmentation.revisions import MaskRevision
from clipflow.segmentation.storage import MaskStorage

_publication_lock = RLock()


class MaskRegistryStore:
    """Read a fresh project snapshot per operation and serialize in-process edits."""

    def __init__(self, root: Path):
        self.storage = MaskStorage(root)
        self.path = self.storage.root / "masks" / "registry.json"

    def _read(self) -> MaskRegistry:
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return MaskRegistry()
        return MaskRegistry.model_validate_json(data)

    def _publish(self, current: MaskRegistry, updated: ProjectMask) -> None:
        masks = {m.id: m for m in current.masks}
        masks[updated.id] = updated
        registry = MaskRegistry(masks=tuple(masks.values()))
        write_json_atomic(self.path, registry.model_dump(mode="json"))

    def list_masks(self) -> tuple[ProjectMask, ...]:
        """Read names and version metadata without decoding archives."""
        return self._read().masks

    def resolve(self, mask_id: str, version: int | None = None) -> MaskTrack:
        return self._read().get(mask_id).resolve(version)

    def register(self, mask_id: str, track: MaskTrack, generator: str, recipe: dict) -> MaskVersion:
        """Append and activate a verified track, even after an earlier rollback."""
        self.storage.load(track)
        # Point and box tuples from SAM must round-trip as JSON arrays.
        return self._append(mask_id, track, generator, json.loads(canonical_json_dumps(recipe)))

    def _append(self, mask_id: str, track: MaskTrack, generator: str, recipe: dict) -> MaskVersion:
        with _publication_lock:
            current = self._read()
            history = next((m.versions for m in current.masks if m.id == mask_id), ())
            number = max((v.version for v in history), default=0) + 1
            entry = MaskVersion(version=number, track=track, generator=generator, recipe=recipe)
            updated = ProjectMask(id=mask_id, active_version=number, versions=(*history, entry))
            self._publish(current, updated)
            return entry

    def activate(self, mask_id: str, version: int) -> MaskTrack:
        """Switch a verified selection without adding a version."""
        with _publication_lock:
            current = self._read()
            mask = current.get(mask_id)
            track = mask.resolve(version)
            self.storage.load(track)
            self._publish(current, ProjectMask(id=mask_id, versions=mask.versions, active_version=version))
            return track

    def refine_edges(self, mask_id: str, settings: MaskEdges, version: int | None = None) -> MaskVersion:
        """Append a refinement of the selected version, defaulting to the active one."""
        mask = self._read().get(mask_id)
        source_version = mask.active_version if version is None else version
        track = mask.resolve(source_version)
        original = self.storage.load(track)
        # Snapshot each result as it arrives rather than retaining a third full track.
        revision = original.replace_tail(
            0, ((index, refine_mask_edges(frame, settings)) for index, frame in enumerate(original.masks))
        )
        refined = self.storage.save(
            revision,
            source_id=track.source_id,
            start_frame=track.start_frame,
            fps=Fraction(track.fps_num, track.fps_den),
        )
        recipe = {"source_version": source_version, **settings.model_dump(mode="json")}
        return self._append(mask_id, refined, "refine_edges", recipe)

    def register_key(
        self,
        mask_id: str,
        frames: Iterable[np.ndarray],
        *,
        source_id: str,
        start_frame: int,
        fps: Fraction,
        **recipe,
    ) -> MaskVersion:
        """Generate a mask in output frame order and store its complete key settings."""
        settings = KeyRecipe(**recipe).model_dump(mode="json")
        revision = MaskRevision(tuple(key_mask(frame, **settings) for frame in frames))
        track = self.storage.save(revision, source_id=source_id, start_frame=start_frame, fps=fps)
        # The save already verified an existing asset or wrote this revision directly.
        return self._append(mask_id, track, settings["kind"], settings)
