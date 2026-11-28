"""Parse CLI arguments and dispatch to the selected command family."""

import logging
import sys
from importlib import import_module
from typing import Optional

from clipflow.interfaces.parser import build_parser


def main(argv: Optional[list[str]] = None) -> int:
    """Parse a command and dispatch to its owning command family.

    :returns: Command exit status, or zero after showing help without a command.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    handlers = {
        "audit-library-cut": ("cut_audit", "handle_cut_audit"),
        "generate-library": ("library", "handle_generate_library"),
        "attribute-speakers": ("speakers", "handle_attribute_speakers"),
        "generate": ("generation", "handle_generate"),
        "inspect-plan": ("reviews", "handle_inspect_plan"),
        "describe-scenes": ("reviews", "handle_describe_scenes"),
        "index-library": ("sources", "handle_library_indexing"),
        "library-status": ("sources", "handle_library_indexing"),
        "import-videos": ("sources", "handle_import_videos"),
        "index-source": ("sources", "handle_index_source"),
        "describe-source": ("sources", "handle_source_descriptions"),
        "review-source": ("sources", "handle_source_descriptions"),
        "search-source": ("search", "handle_source_search"),
        "cache": ("cache", "handle_cache"),
        "step": ("steps", "handle_step"),
    }
    target = handlers.get(args.command)
    if target is None:
        return 0
    family, handler_name = target
    module = import_module(f"clipflow.interfaces.commands.{family}")
    return getattr(module, handler_name)(args)


if __name__ == "__main__":
    sys.exit(main())
