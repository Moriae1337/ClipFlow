"""Record fresh model responses and replay explicitly selected runs offline."""

import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from typing import Optional, cast

from pydantic import BaseModel

from clipflow.contracts.inference import DirectorRequest, StructuredModel
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.tracing import annotate_trace

logger = logging.getLogger(__name__)

# Bump when provider request serialization or generation defaults change.
_RECORDING_FORMAT = 1


def _serialize(value) -> str:
    """Preserve prompt metadata ordering and reject non-finite JSON numbers."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _digest(text: str) -> str:
    """Fingerprint exact UTF-8 request or response text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ModelRecording:
    """Always query in fresh mode; replay matching recorded answers without fallback.

    :param directory: New run directory for recording, existing run directory for replay.
    """

    def __init__(self, provider: StructuredModel, directory: Path, *, replay: bool = False):
        self._provider = provider
        self._lock = Lock()
        self.directory = Path(directory)
        self.replay = replay
        self._sequence = 0
        self._replayed: dict[str, int] = {}
        if replay:
            if not self.directory.is_dir():
                raise RuntimeError(f"Model replay directory does not exist: {self.directory}")
        else:
            self.directory.mkdir(parents=True, exist_ok=False)

    def __getattr__(self, name):
        return getattr(self._provider, name)

    def generate(self, request: DirectorRequest, repair_hint: Optional[str] = None) -> str:
        """Save raw answers before downstream validation, or require an exact replay.

        :raises RuntimeError: For missing, exhausted or corrupted replay records.
        Provider and recording I/O failures propagate; replay never invokes the provider.
        """
        identity = _serialize(
            {
                "format": _RECORDING_FORMAT,
                "provider": self.name,
                "model": self.model,
                "system_prompt": request.system_prompt,
                "storyboard": request.storyboard,
                "schema": cast(type[BaseModel], request.response_schema).model_json_schema(),
                "cards": [
                    {
                        "scene_id": card.candidate_index,
                        "mime_type": card.mime_type,
                        "sha256": hashlib.sha256(card.image_bytes).hexdigest(),
                    }
                    for card in sorted(request.scene_cards, key=lambda item: item.candidate_index)
                ],
                "repair_hint": repair_hint,
            }
        )
        key = _digest(identity)
        if self.replay:
            with self._lock:
                return self._replay(key, identity)

        response = self._provider.generate(request, repair_hint=repair_hint)
        with self._lock:
            self._sequence += 1
            path = self.directory / f"{self._sequence:04d}-{key}.json"
            write_json_atomic(
                path,
                {
                    "format": _RECORDING_FORMAT,
                    "request": json.loads(identity),
                    "response": response,
                    "response_sha256": _digest(response),
                },
            )
        annotate_trace(model_recordings=1, model_record_path=str(path))
        logger.info("Model response saved before validation: %s", path)
        return response

    def _replay(self, key: str, identity: str) -> str:
        """Validate and consume one exact answer while holding the cursor lock."""
        records = sorted(self.directory.glob(f"*-{key}.json"))
        position = self._replayed.get(key, 0)
        if position >= len(records):
            raise RuntimeError(
                "Model replay has no unused answer for this exact request. "
                "Inputs/model may have changed; no API call was made. "
                f"Recording: {self.directory}"
            )
        path = records[position]
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            response = saved["response"]
            if (
                saved["format"] != _RECORDING_FORMAT
                or _serialize(saved["request"]) != identity
                or not isinstance(response, str)
                or saved["response_sha256"] != _digest(response)
            ):
                raise ValueError("record identity or response checksum differs")
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Model replay record is invalid: {path}") from error
        self._replayed[key] = position + 1
        annotate_trace(model_replay_hits=1, model_record_path=str(path))
        logger.info("Model replay: %s (no API request)", path)
        return response
