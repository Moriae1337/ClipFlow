"""Compare short SFX takes in context with synthetic nonmusical noise fixtures."""

import json

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.workspace import Workspace
from clipflow.sound.sfx.sfx_audition import audition_sfx
from clipflow.sound.sfx.sfx_recipes import save_sfx_recipe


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


def test_muted_take_is_still_available(context):
    a, b = compare(context, [dict(layer(), muted=True)])["takes"]
    assert "no_audible_change" in b["flags"]
    assert a["audio_lock"]["master_sha256"] == b["audio_lock"]["master_sha256"]


def test_match_uses_late_source_window_and_keeps_cue(context):
    pcm = np.zeros(14 * 48000)
    pcm[12 * 48000:12 * 48000 + 480] = 0.2
    pcm[13 * 48000:13 * 48000 + 480] = 0.8
    sf.write(context.root / "sfxs/chain.wav", pcm, 48000)
    match = dict(path="sfxs/chain.wav", best_window=dict(start=10.5, end=12.5), title="Chain")
    result = compare(context, variants=None, paths=[match, "sfxs/click.wav"])
    fitted = result["takes"][2]
    plan = json.loads((context.root / fitted["plan"]).read_text())
    event = plan["tracks"][1]["events"][0]
    assert 10.5 < event["offset"] < 12
    assert event["offset"] + event["duration"] == pytest.approx(12.5)
    assert event["at"] + 12.005 - event["offset"] == pytest.approx(result["local_at"])
    assert abs(fitted["peak_offset_ms"]) <= 5
    assert result["takes"][-1]["name"] == "Layered"


@pytest.mark.parametrize("start,end", [(1, 1), (0, 11), (0, 1e-8)])
def test_invalid_match_window(context, start, end):
    match = dict(path="sfxs/click.wav", best_window=dict(start=start, end=end))
    with pytest.raises(ValueError, match="window|Window"):
        compare(context, variants=None, paths=[match])


def test_overload_preserves_diagnostics(context):
    row = compare(context, [layer(gain_db=30)])["takes"][1]
    assert row["premaster_over_fs"] > 0 and "overload" in row["flags"]


def test_partial_event_is_reported(context):
    row = compare(context, [layer(at=0.95)])["takes"][1]
    assert "truncated_event" in row["flags"]


def test_missing_base_tail(context):
    with pytest.raises(ValueError, match="Incomplete"):
        compare(context, end=4)


def test_cue_end_is_exclusive(context):
    with pytest.raises(ValueError, match="cue"):
        compare(context, at=2.5)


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


def test_absolute_paths_inside_the_workspace_are_shortened(context, tmp_path_factory):
    report = compare(context, base=str(context.root / "base.wav"))
    assert [t["name"] for t in report["takes"]] == ["Original", "Test"]
    assert str(context.root) not in str(report)
    outside = tmp_path_factory.mktemp("other") / "base.wav"
    outside.write_bytes((context.root / "base.wav").read_bytes())
    with pytest.raises(ValueError):
        compare(context, base=str(outside))


def test_separated_stem_can_be_layered(context):
    folder = context.root / "output/mcp" / ("stems-" + "a" * 32)
    folder.mkdir(parents=True)
    (folder / "effects.wav").write_bytes((context.root / "sfxs/click.wav").read_bytes())
    path = folder.relative_to(context.root).as_posix() + "/effects.wav"
    take = compare(context, [layer(path=path)])["takes"][1]
    saved = save_sfx_recipe(context, "Hit", take["plan"], take["audio_lock"]["version"], ["Tick"], 1)
    assert saved["name"] == "Hit"
    with pytest.raises(ValueError, match="shared SFX"):
        save_sfx_recipe(context, "Hit", take["plan"], take["audio_lock"]["version"], ["Tick"], 1, personal=True)
