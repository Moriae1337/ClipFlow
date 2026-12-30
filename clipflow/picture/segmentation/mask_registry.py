"""Publish and read named mask versions."""

import json
from pathlib import Path
from threading import RLock

from clipflow.core.contracts.mask import MaskRegistry, MaskTrack, MaskVersion, ProjectMask
from clipflow.core.files import canonical_json_dumps, write_json_atomic
from clipflow.picture.segmentation.storage import MaskStorage

_publication_lock = RLock()


class MaskRegistryStore:
    """Read a fresh project snapshot per operation and serialize in-process edits."""

    def __init__(self, root: Path):
        self.storage = MaskStorage(root)
        self.path = self.storage.root / "masks" / "registry.json"

    def snapshot(self) -> MaskRegistry:
        """Read one validated registry without decoding mask archives."""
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
        return self.snapshot().masks

    def resolve(self, mask_id: str, version: int | None = None) -> MaskTrack:
        return self.snapshot().get(mask_id).resolve(version)

    def register(self, mask_id: str, track: MaskTrack, generator: str, recipe: dict) -> MaskVersion:
        """Append a verified track as the active version."""
        self.storage.load(track)
        # Point and box tuples from SAM must round-trip as JSON arrays.
        recipe = json.loads(canonical_json_dumps(recipe))
        with _publication_lock:
            current = self.snapshot()
            history = next((m.versions for m in current.masks if m.id == mask_id), ())
            number = max((v.version for v in history), default=0) + 1
            entry = MaskVersion(version=number, track=track, generator=generator, recipe=recipe)
            updated = ProjectMask(id=mask_id, active_version=number, versions=(*history, entry))
            self._publish(current, updated)
            return entry
