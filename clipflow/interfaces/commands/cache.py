"""Cache command execution and publication."""

import json

from clipflow.infrastructure.cache import VideoAnalysisCache
from clipflow.infrastructure.cache_store import default_cache_dir


def handle_cache(args) -> int:
    """Print cache statistics or clear cache-owned entries; preserve durable assets."""
    cache = VideoAnalysisCache((args.cache_dir or default_cache_dir()).expanduser().resolve())
    if args.action == "clear":
        removed = cache.clear()
        print(json.dumps({"cache_dir": str(cache.directory), "removed_entries": removed}))
    else:
        print(
            json.dumps(
                {
                    "cache_dir": str(cache.directory),
                    "entries": cache.entry_count(),
                    "size_bytes": cache.size_bytes(),
                    "limit_bytes": cache.max_bytes,
                }
            )
        )
    return 0
