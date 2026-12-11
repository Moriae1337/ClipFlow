"""Search catalog evidence locally."""

import json
import logging

from clipflow.application.sources.search import search_source


def handle_source_search(args) -> int:
    """Search indexed evidence locally."""
    try:
        result = search_source(
            args.video,
            args.catalog,
            args.query,
            output_path=args.output,
            limit=args.limit,
            recipe_id=args.recipe_id,
            min_duration=args.min_duration,
            max_results=args.max_results,
            rebuild_index=args.rebuild_index,
            search_mode=args.search_mode,
            min_similarity=args.min_similarity,
        )
        print(json.dumps({**result, "output": str(result["output"]), "review": str(result["review"])}))
        return 0
    except Exception as error:
        logging.error("Catalog search failed: %s", error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
