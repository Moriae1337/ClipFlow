"""Build the whole-source overview a voice story reads: every block, or every episode plus the blocks that matter."""

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

from clipflow.dialogue.story.sequences import OVERVIEW_BLOCKS_CHARS


def _size(entries: List[Dict[str, Any]]) -> int:
    return len(json.dumps(entries, ensure_ascii=False))


def _block(block: Dict[str, Any], lean: bool = False) -> Dict[str, Any]:
    entry = dict(block_id=f"block-{block['index']}", block_index=block["index"], start=block["start"],
                 end=block["end"], summary=block["summary"], shot_count=block.get("shot_count", 0))
    if not lean and block.get("uncertainty"):
        entry["uncertainty"] = block["uncertainty"]
    return entry


def _episode(episode: Dict[str, Any]) -> Dict[str, Any]:
    return dict(block_id=f"episode-{episode['index']}", start=episode["start"], end=episode["end"],
                summary=f"{episode['title']}: {episode['summary']}")


def story_overview(
    block_map: Dict[str, Any],
    episode_map: Optional[Dict[str, Any]] = None,
    focus_seconds: Sequence[float] = (),
    limit: int = OVERVIEW_BLOCKS_CHARS,
) -> Dict[str, Any]:
    """Return ``overview_context`` for a voice story that always covers the whole source.

    Every block is sent while it fits, first with and then without uncertainty. Past that, every
    episode is sent with the blocks that hold ``focus_seconds`` (candidate lines) in detail.

    :param focus_seconds: Source seconds whose blocks matter most, such as candidate line starts.
    """
    blocks = block_map["blocks"]
    entries = [_block(b) for b in blocks]
    if _size(entries) > limit:
        entries = [_block(b, lean=True) for b in blocks]
    if _size(entries) > limit:
        focus = [b for b in blocks if any(b["start"] <= t < b["end"] for t in focus_seconds)]
        if episode_map is not None:
            entries = [_episode(e) for e in episode_map["episodes"]]
        else:
            # No episodes yet: an even spread still shows the whole source, coarser.
            step = max(1, -(-_size(entries) // limit))
            entries = [_block(b, lean=True) for b in blocks[::step]]
        shown = {e.get("block_index") for e in entries}
        for block in focus:
            entry = _block(block, lean=True)
            if block["index"] not in shown and _size(entries + [entry]) <= limit:
                entries.append(entry)
        # Episodes, sampled blocks and detailed blocks read in source order.
        entries.sort(key=lambda e: (e["start"], "block_index" in e))
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return dict(source_id=block_map["source_id"], analysis_id=block_map["analysis_id"],
                overview_digest=digest, blocks=entries)
