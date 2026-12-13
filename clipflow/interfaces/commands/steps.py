"""Run one pipeline step from the command line."""

import json
import logging
from pathlib import Path

from clipflow.infrastructure.data_paths import configured_catalog


def handle_step(args) -> int:
    """List the steps, or run one with ``--in key=value`` inputs into ``--out``."""
    from clipflow.application import steps

    if args.list or not args.step:
        print(json.dumps(steps.list_steps(), indent=2, ensure_ascii=False))
        return 0
    try:
        inputs = {}
        for item in args.inputs:
            key, separator, value = item.partition("=")
            if not separator or not key:
                raise ValueError(f"--in takes key=value, got {item!r}")
            inputs[key] = value
        if args.out is None:
            raise ValueError("Choose the output file with --out")
        spec = steps.STEPS.get(args.step)
        if spec and "catalog" in spec.optional and "catalog" not in inputs:
            catalog = configured_catalog(Path.cwd().resolve())
            if catalog is not None:
                inputs["catalog"] = str(catalog)
        print(json.dumps(steps.run_step(args.step, inputs, args.out), ensure_ascii=False))
        return 0
    except Exception as error:
        logging.error("Step %s failed: %s", args.step, error)
        print(json.dumps({"status": "error", "message": str(error)}))
        return 1
