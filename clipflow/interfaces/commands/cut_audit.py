"""Prepare sampled cut evidence and optionally apply an explicit review."""

import json
import logging

from clipflow.application.editing.cut_audit import prepare_cut_audit, review_cut_audit


def handle_cut_audit(args):
    try:
        result = prepare_cut_audit(args.cut_dir, args.output_dir)
        if args.ai_audit:
            from clipflow.interfaces.commands.providers import create_provider

            result = review_cut_audit(args.output_dir, provider=create_provider(args))
        elif args.audit_response is not None:
            with args.audit_response.open(encoding="utf-8") as source:
                response = source.read(256 * 1024 + 1)
            result = review_cut_audit(args.output_dir, response=response)
        print(json.dumps(result))
        return 0
    except Exception as error:
        logging.error("Cut audit failed: %s", error)
        print(json.dumps(dict(status="error", message=str(error))))
        return 1
