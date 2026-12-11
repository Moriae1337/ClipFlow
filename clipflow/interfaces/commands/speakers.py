"""CLI entry for local voice attribution and saved identity responses."""

import json
import logging

from clipflow.application.speaker_transcripts import build_speaker_review


def handle_attribute_speakers(args) -> int:
    """Publish an attributed transcript and review, preserving all input files."""
    try:
        result = build_speaker_review(
            args.video,
            args.transcript,
            args.output_dir,
            turns_path=args.turns,
            segmentation_model=args.segmentation_model,
            embedding_model=args.embedding_model,
            num_speakers=args.num_speakers,
            threshold=args.threshold,
            references_path=args.references,
            context=args.context,
            provider=None,
            response_path=args.response,
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except Exception:
        logging.exception("Could not attribute transcript speakers")
        return 1
