"""Measure synthetic transcript preparation separately from ASR and model inference."""

import argparse
import json
import time

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
from clipflow.dialogue.preparation.moments import PreparedMomentReview, materialize_moments
from clipflow.dialogue.speakers import attribute_speech


def benchmark(count: int, compare_public: bool = False) -> dict:
    """Measure owned preparation and empty-response binding on synthetic speech."""
    if not 1 <= count <= 10_000:
        raise ValueError("Use 1–10000 synthetic segments")
    analysis = SpeechAnalysis(
        file_path="synthetic.mp4",
        duration=count * 3,
        segments=[
            SpeechSegment(
                text=f"Synthetic line {i}.",
                start=i * 3,
                end=i * 3 + 2.5,
                words=[
                    WordTimestamp(
                        word=f"w{j}", start=i * 3 + j * 0.2, end=i * 3 + j * 0.2 + 0.15, probability=0.9
                    )
                    for j in range(10)
                ],
            )
            for i in range(count)
        ],
    )
    turns = [dict(start=i * 3, end=i * 3 + 2.5, speaker_id=f"voice_{i % 2}") for i in range(count)]
    start = time.perf_counter()
    attribution = attribute_speech(analysis, "synthetic", turns, method="synthetic-fixture").model_dump(
        mode="json"
    )
    attribution_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prepared = PreparedMomentReview(analysis, "synthetic", speaker_attribution=attribution)
    requests = prepared.requests
    prepare_seconds = time.perf_counter() - start
    raw = json.dumps(dict(status="insufficient_context", moments=[]))
    start = time.perf_counter()
    results = [prepared.materialize(i, request, raw) for i, request in enumerate(requests)]
    materialize_seconds = time.perf_counter() - start
    report = dict(
        synthetic=True,
        model_calls=0,
        asr_calls=0,
        segments=count,
        words=count * 10,
        source_seconds=count * 3,
        windows=len(requests),
        attribution_seconds=attribution_seconds,
        prepare_seconds=prepare_seconds,
        materialize_empty_seconds=materialize_seconds,
    )
    if compare_public:
        start = time.perf_counter()
        baseline = [
            materialize_moments(analysis, "synthetic", request, raw, speaker_attribution=attribution)
            for request in requests
        ]
        report["public_materialize_empty_seconds"] = time.perf_counter() - start
        assert baseline == results
        report["empty_outputs_equal"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segments", type=int, default=240)
    parser.add_argument("--compare-public", action="store_true")
    args = parser.parse_args()
    print(json.dumps(benchmark(args.segments, args.compare_public), indent=2))
