"""Check dry source audition and level-matched mixes in Python."""

from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.workspace import Workspace
from clipflow.sound.sound_timeline import SourceComparison, compare_source


def test_dry_audio_order_gain_and_reuse(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path)
    calls = []

    def bandit(x):
        calls.append("bandit")
        return dict(speech=x / 2, effects=x / 4)

    def demucs(x):
        calls.append("demucs")
        return x / 8

    monkeypatch.setattr("clipflow.sound.bandit.BanditEffectsSeparator", lambda: SimpleNamespace(stems=bandit))
    monkeypatch.setattr("clipflow.source.dialogue.demucs.DemucsDialogueSeparator", lambda: SimpleNamespace(vocals=demucs))

    def audition(stems, level):
        sf.write(tmp_path / "input.wav", np.full((44100, 2), level), 44100)
        options = dict(path="input.wav", start=0.25, end=0.75, stems=stems)
        report = compare_source(workspace, SourceComparison(**options))
        assert report["stem_origin"] == 0.25 and report["levels"] == "source_gain"
        assert report["listening"] == "not_verified"
        scale = dict(original=1, speech=0.5, effects=0.25, demucs_vocals=0.125)
        assert list(report["stems"]) == ["original", *stems]
        assert "takes" not in report
        for name, path in report["stems"].items():
            data, rate = sf.read(tmp_path / path)
            assert len(data) == rate // 2
            np.testing.assert_allclose(data[100:-100], level * scale[name], atol=0.0001)

    audition(["demucs_vocals"], 0.5)
    assert calls == ["demucs"]
    audition(["demucs_vocals", "speech"], 0.5)
    assert calls == ["demucs", "bandit"]
    audition(["effects"], 0.25)
    assert calls == ["demucs", "bandit", "bandit"]


def test_invalid_dry_comparison(subtests):
    for options in (
        dict(stems=[]), dict(stems=["effects", "effects"]), dict(stems=["unknown"]),
        *(dict(stems=["speech"], **{key: value}) for key, value in
          dict(model="both", environment=False, bed="bed.wav", bed_start=0).items()),
    ):
        with subtests.test(options=options), pytest.raises(ValueError):
            SourceComparison(path="input.wav", start=0, end=1, **options)


def test_level_matched_previews(tmp_path, monkeypatch):
    stems = {}
    for i, name in enumerate(("original", "speech", "demucs_vocals", "effects", "context")):
        stems[name] = name + ".wav"
        sf.write(tmp_path / stems[name], np.random.default_rng(i).normal(0, .01, (24000, 2)), 48000)
    monkeypatch.setattr("clipflow.sound.sound_timeline.separate_audio",
                        lambda *args: dict(stems=stems, samples=24000, sample_rate=48000))
    request = SourceComparison(path="original.wav", start=0, end=.5, bed="context.wav")
    report = compare_source(Workspace(tmp_path), request)
    assert [take["name"] for take in report["takes"]] == ["Original", "BandIt", "Demucs"]
    for take in report["takes"]:
        master, rate = sf.read(tmp_path / take["master"])
        preview, preview_rate = sf.read(tmp_path / take["preview"])
        assert rate == preview_rate == 48000
        assert len(preview) == 24000
        gain = report["target_lufs"] - take["lufs"]
        np.testing.assert_allclose(preview, master * 10 ** (gain / 20), atol=2e-7)


def test_invalid_source_comparison():
    with pytest.raises(ValueError, match="ten seconds"):
        SourceComparison(path="original.wav", start=0, end=11)
    with pytest.raises(ValueError, match="Environment"):
        SourceComparison(path="original.wav", start=0, end=1, model="demucs")
