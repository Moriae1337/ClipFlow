"""Publish named mask versions and select revisions without rewriting pixels."""

import json
from collections.abc import Callable, Iterable
from fractions import Fraction
from pathlib import Path
from threading import RLock
from typing import Literal, get_args

import cv2
import numpy as np

from clipflow.core.contracts.mask import MaskRegistry, MaskTrack, MaskVersion, ProjectMask
from clipflow.core.files import canonical_json_dumps, write_json_atomic
from clipflow.picture.segmentation.mask_tools import KeyRecipe, MaskEdges, MatteCleanup, key_mask
from clipflow.picture.segmentation.mask_tools import clean_matte as clean_mask_frame
from clipflow.picture.segmentation.mask_tools import refine_edges as refine_mask_edges
from clipflow.picture.segmentation.storage import MaskRevision, MaskStorage, check_mask

MaskOperation = Literal["union", "subtract", "intersect", "multiply", "invert"]


def validate_operands(operation: MaskOperation, *, has_right: bool) -> None:
    """Reject unknown operations and missing or unused operands before decoding."""
    if operation not in get_args(MaskOperation):
        raise ValueError(f"Unknown mask operation: {operation}")
    if operation == "invert" and has_right:
        raise ValueError("Invert requires exactly one mask.")
    if operation != "invert" and not has_right:
        raise ValueError(f"{operation} requires two masks.")


def combine_masks(a: np.ndarray, b: np.ndarray | None = None, *, operation: MaskOperation) -> np.ndarray:
    """Return independent coverage with saturated subtraction and rounded multiplication."""
    validate_operands(operation, has_right=b is not None)
    check_mask(a)
    if b is None:
        return 255 - a
    check_mask(b)
    if a.shape != b.shape:
        raise ValueError("Mask resolution mismatch.")
    if operation == "union":
        return np.maximum(a, b)
    if operation == "subtract":
        return cv2.subtract(a, b)
    if operation == "intersect":
        return np.minimum(a, b)
    return cv2.multiply(a, b, scale=1 / 255)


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
        return self._filter(
            mask_id,
            version,
            "refine_edges",
            settings.model_dump(mode="json"),
            lambda frame: refine_mask_edges(frame, settings),
        )

    def clean_matte(self, mask_id: str, settings: MatteCleanup, version: int | None = None) -> MaskVersion:
        """Append and activate a cleaned copy of the selected or currently active version."""
        return self._filter(
            mask_id,
            version,
            "clean_matte",
            settings.model_dump(mode="json"),
            lambda frame: clean_mask_frame(frame, settings),
        )

    def _filter(
        self,
        mask_id: str,
        version: int | None,
        generator: str,
        settings: dict,
        process: Callable[[np.ndarray], np.ndarray],
    ) -> MaskVersion:
        mask = self._read().get(mask_id)
        source_version = mask.active_version if version is None else version
        track = mask.resolve(source_version)
        original = self.storage.load(track)
        # Snapshot each result as it arrives rather than retaining a third full track.
        revision = original.replace_tail(
            0, ((index, process(frame)) for index, frame in enumerate(original.masks))
        )
        refined = self.storage.save(
            revision,
            source_id=track.source_id,
            start_frame=track.start_frame,
            fps=Fraction(track.fps_num, track.fps_den),
        )
        recipe = {"source_version": source_version, **settings}
        return self._append(mask_id, refined, generator, recipe)

    def combine(
        self,
        output_id: str,
        left_id: str,
        right_id: str | None = None,
        *,
        operation: MaskOperation,
        left_version: int | None = None,
        right_version: int | None = None,
    ) -> MaskVersion:
        """Publish a combined mask using one snapshot of the input versions.

        Raises:
            ValueError: If the sources, frame grids or placement intervals differ.
        """
        validate_operands(operation, has_right=right_id is not None)
        if not isinstance(output_id, str) or not output_id.strip():
            raise ValueError("Expected a nonempty output mask ID.")
        if right_id is None and right_version is not None:
            raise ValueError("A right version requires a right mask.")
        registry = self._read()
        left = registry.get(left_id)
        if left_version is None:
            left_version = left.active_version
        track = left.resolve(left_version)
        fps = Fraction(track.fps_num, track.fps_den)
        recipe = {"operation": operation, "left_id": left_id, "left_version": left_version}
        other = None
        if right_id is not None:
            right = registry.get(right_id)
            if right_version is None:
                right_version = right.active_version
            other = right.resolve(right_version)
            if (other.start_frame, other.frame_count) != (track.start_frame, track.frame_count):
                raise ValueError("Mask frame intervals must match.")
            other.validate_compatibility(
                source_id=track.source_id,
                width=track.width,
                height=track.height,
                fps=fps,
                total_frames=track.start_frame + track.frame_count,
            )
            recipe.update(right_id=right_id, right_version=right_version)

        a = self.storage.load(track)
        b = None
        if other is not None:
            b = a if other == track else self.storage.load(other)
        combined = a.replace_tail(
            0,
            (
                (i, combine_masks(frame, b.masks[i] if b is not None else None, operation=operation))
                for i, frame in enumerate(a.masks)
            ),
        )
        saved = self.storage.save(combined, source_id=track.source_id, start_frame=track.start_frame, fps=fps)
        return self._append(output_id, saved, "combine", recipe)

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
