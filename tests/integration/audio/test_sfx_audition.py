"""Compare short SFX takes in context with synthetic nonmusical noise fixtures."""

import numpy as np
import pytest
import soundfile as sf

from clipflow.application.editing.audio_review import listen_audio
from clipflow.application.editing.audio_timeline import audio_digest
from clipflow.application.editing.sfx_audition import audition_sfx
from clipflow.application.editing.sfx_recipes import save_sfx_recipe
from clipflow.application.mcp.workspace import Workspace


@pytest.fixture
def context(tmp_path):
    (tmp_path / "sfxs").mkdir()
    rng = np.random.default_rng(78)
    bed = rng.normal(0, 0.005, (3 * 48000, 2))
    bed[72000:72500] += 0.17
    sf.write(tmp_path / "base.wav", bed, 48000, subtype="PCM_24")
    sf.write(tmp_path / "sfxs/click.wav", rng.uniform(-0.2, 0.2, 9600), 48000)
    return Workspace(tmp_path)


def layer(**event):
    source = dict(path="sfxs/click.wav", duration=0.15, at=0)
    source.update(event)
    return dict(role="sfx", name="Tick", events=[source])


def compare(ws, tracks=None, **options):
    args = dict(
        base="base.wav", start=0.5, end=2.5, at=1.5, variants=[dict(name="Test", tracks=tracks or [layer()])]
    )
    args.update(options)
    return audition_sfx(ws, **args)


def test_output_contains_listenable_base_and_candidate(context):
    checksum = audio_digest(context.root / "base.wav")
    report = compare(context)
    assert report["listening"] == "not_verified"
    assert [t["name"] for t in report["takes"]] == ["Original", "Test"]
    for row in report["takes"]:
        assert listen_audio(context, row["preview"], 0, 2).startswith(b"RIFF")
        assert row["matched"] and row["preview_gain_db"] <= 0
        assert row["lufs"] + row["preview_gain_db"] == pytest.approx(report["target_lufs"])
    assert checksum == audio_digest(context.root / "base.wav")


def test_anchor_and_unaffected_sections(context):
    report = compare(context, [layer(at=-0.25)])
    assert report["local_at"] == 1
    a, b = report["takes"]
    assert b["events"][1]["timeline_anchor"] == 36000
    x, y = [sf.read(context.root / t["master"])[0] for t in (a, b)]
    assert np.array_equal(x[:36000], y[:36000])
    assert np.array_equal(x[48000:], y[48000:])
    assert np.max(abs(x - y)) > 0.01


def test_report_masks_only_in_marked_window(context):
    row = compare(context, speech=[dict(start=0.56, end=0.97), dict(start=1.5, end=1.68)])["takes"][1]
    assert "speech_overlap" in row["flags"]
    assert row["speech_checks"][0]["max_relative_band_db"] is None
    assert row["speech_checks"][1]["max_relative_band_db"] > -12


def test_double_accent_flag_is_advisory(context):
    report = compare(context)
    assert "existing_accent_check_for_double_hit" in report["takes"][1]["flags"]
    assert "winner" not in report


def test_late_peak(context):
    row = compare(context, [layer(at=0.35)])["takes"][1]
    assert row["peak_offset_ms"] >= 350
    assert "peak_away_from_cue" in row["flags"]


def test_muted_take_is_still_available(context):
    a, b = compare(context, [dict(layer(), muted=True)])["takes"]
    assert "no_audible_change" in b["flags"]
    assert a["audio_lock"]["master_sha256"] == b["audio_lock"]["master_sha256"]


def test_overload_preserves_diagnostics(context):
    row = compare(context, [layer(gain_db=30)])["takes"][1]
    assert row["premaster_over_fs"] > 0 and "overload" in row["flags"]


def test_partial_event_is_reported(context):
    row = compare(context, [layer(at=0.95)])["takes"][1]
    assert "truncated_event" in row["flags"]


def test_short_source_is_visible(context):
    row = compare(context, [layer(duration=0.33)])["takes"][1]
    assert row["events"][1]["source_short"]
    assert "truncated_event" in row["flags"]


def test_echo_tail_risk(context):
    track = dict(layer(at=0.65), effects=[dict(id="echo", kind="delay", delay_ms=250, repeats=2)])
    row = compare(context, [track])["takes"][1]
    assert any("tail" in flag for flag in row["flags"])


def test_silent_baseline_cannot_claim_loudness_match(context):
    sf.write(context.root / "base.wav", np.zeros(144000), 48000)
    a, b = compare(context)["takes"]
    assert a["lufs"] is None and not a["matched"]


def test_no_mutation_on_invalid_window(context):
    with pytest.raises(ValueError, match="window"):
        compare(context, end=6)
    assert not (context.root / "output").exists()


def test_missing_base_tail(context):
    with pytest.raises(ValueError, match="Incomplete"):
        compare(context, end=4)


def test_cue_end_is_exclusive(context):
    with pytest.raises(ValueError, match="cue"):
        compare(context, at=2.5)


def test_invalid_speech_ranges(context):
    with pytest.raises(ValueError, match="Speech"):
        compare(context, speech=[dict(start=1.5, end=1.4)])


def test_duplicate_choice_names(context):
    with pytest.raises(ValueError, match="unique"):
        compare(context, variants=[dict(name="Air", tracks=[layer()]), dict(name="air", tracks=[layer()])])


def test_no_capture_of_base(context):
    with pytest.raises(ValueError, match="base"):
        compare(context, [layer(path="base.wav")])


def test_file_from_different_workspace(context):
    with pytest.raises(ValueError, match="portable"):
        compare(context, base="../other.wav")


def test_substitution_between_audition_and_save_is_rejected(context):
    take = compare(context)["takes"][1]
    sf.write(context.root / "sfxs/click.wav", np.zeros(9600), 48000)
    with pytest.raises(ValueError, match="since audition"):
        save_sfx_recipe(context, "Tick", take["plan"], take["audio_lock"]["version"], ["Tick"], 1)


def test_audition_can_be_saved_without_the_base(context):
    take = compare(context)["takes"][1]
    saved = save_sfx_recipe(context, "Tick", take["plan"], take["audio_lock"]["version"], ["Tick"], 1)
    assert saved["name"] == "Tick"
