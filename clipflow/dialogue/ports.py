"""Contracts for source dialogue recognition."""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol

from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.models import DialogueOption, IsolatedDialogue


class SpeechAnalysisCache(Protocol):
    """Reuse recognition results without depending on video cache implementation."""

    def speech_for(
        self,
        video_path: Path,
        settings: dict,
        transcribe: Callable[[], Optional[SpeechAnalysis]],
    ) -> Optional[SpeechAnalysis]:
        """Return retained speech or call recognition once on a cache miss."""
        ...


class DialogueTranscriber(Protocol):
    """Recognize full sources using implementation-owned settings and caching."""

    def transcribe(self, video_path: str) -> Optional[SpeechAnalysis]:
        """Recognize a complete source with timestamps in source-video seconds.

        :returns: Transcript, or None for unreadable audio.
        Recognition failures propagate to the calling workflow.
        """
        ...


class DialogueSeparator(Protocol):
    """Produce voice assets for selected phrases in their supplied order."""

    def isolate(self, selected: List[DialogueOption], output_dir: Path) -> Dict[str, IsolatedDialogue]:
        """Separate selected phrases in supplied order into cue-keyed voice assets.

        :returns: Successful stems with phrase ranges in stem-relative seconds;
            implementations may omit failed phrases.
        """
        ...


class CacheStore(Protocol):
    """Cache storage backend providing entry touch and atomic write capabilities."""

    def _touch(self, path: Path) -> None: ...
    def _write_atomic(self, destination: Path, content: bytes) -> None: ...
