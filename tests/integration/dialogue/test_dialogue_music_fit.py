"""Music fit uses explicit audio provenance and preserves whole source proposals."""

import json
import wave

import pytest


def answer(verdict="needs_audition", selected=None):
    return dict(
        selected_proposal=selected,
        assessments=[
            dict(
                proposal_index=0,
                verdict=verdict,
                relation="reinforce",
                reason="A quiet admission could work before the rise; audition the actual delivery.",
                region_start=12,
                region_end=20,
            )
        ],
    )


def wav(path, seconds=1, rate=44100):
    with wave.open(str(path), "wb") as output:
        output.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(b"\0" * (round(seconds * rate) * 4))


@pytest.mark.parametrize("case", ["hash", "window"])
def test_cached_music_mismatch_never_starts_inference(tmp_path, case):
    from clipflow.sound.sfx.sound_cues import music_fit_evidence
    from clipflow.source.catalog.catalog_cache import fingerprint_source

    audio = tmp_path / "music.wav"
    wav(audio, 8)
    cache = tmp_path / "interpretation.json"
    cache.write_text(
        json.dumps(
            dict(
                identity=dict(
                    content_sha256="wrong" if case == "hash" else fingerprint_source(audio),
                    requested_start=0,
                    requested_end=2,
                )
            )
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="audio|window"):
        music_fit_evidence(audio, 0, 8, cache)
