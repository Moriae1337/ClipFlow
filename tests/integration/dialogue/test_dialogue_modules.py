"""Feature dialogue operations without optional models or media processes."""

import sys
from types import SimpleNamespace

import pytest

from clipflow.core.contracts.sound.speech import DialogueOption


@pytest.mark.parametrize("cuda_available,expected_device", [(True, "cuda")])
def test_demucs_adapter_preserves_context_offsets_and_skips_failed_phrase(
    tmp_path, monkeypatch, cuda_available, expected_device,
):
    from clipflow.source.dialogue.demucs import DemucsDialogueSeparator

    commands, saved = [], []

    class Separator:
        samplerate = 44100

        def __init__(self, model, device):
            assert model == "htdemucs"
            assert device == expected_device

        def separate_audio_file(self, path):
            if "failed" in path:
                raise RuntimeError("bad audio")
            return None, {"vocals": "voice tensor"}

    monkeypatch.setitem(sys.modules, "demucs.api", SimpleNamespace(
        Separator=Separator, save_audio=lambda data, path, samplerate: saved.append((data, path, samplerate)),
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
    ))
    options = [DialogueOption("good", "asset", "Hello.", .2, 1, "source.mp4", 1.4, .9),
               DialogueOption("failed", "asset", "Hello.", 2, 3, "source.mp4", 10, .9)]
    results = DemucsDialogueSeparator(runner=commands.append).isolate(options, tmp_path)
    assert list(results) == ["good"]
    assert (results["good"].source_start, results["good"].source_end) == (.2, 1)
    assert commands[0][1] == "-nostdin"
    assert commands[0][3:5] == ["-ss", "0.000"]
    assert commands[0][7:9] == ["-t", "1.400"]
    assert commands[1][3:5] == ["-ss", "1.200"]
    assert saved == [("voice tensor", str(tmp_path / "good_voice.wav"), 44100)]
