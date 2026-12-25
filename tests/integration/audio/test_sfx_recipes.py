"""Exercise selected layer portability and failure boundaries with local recordings."""

import json

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.contracts.sound.sfx import SfxRecipe
from clipflow.core.files import file_digest
from clipflow.core.workspace import Workspace
from clipflow.sound.sfx.sfx_recipes import (
    apply_sfx_recipe,
    inspect_sfx_recipe,
    list_sfx_recipes,
    save_sfx_recipe,
    source_record,
)
from clipflow.sound.sfx.sfx_synthesis import synthesize_sfx
from clipflow.sound.sound_timeline import mix_audio


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "pool").mkdir()
    rng = np.random.default_rng(14)
    for name, rate in (("pool/hit", 44100), ("pool/air", 32000), ("base", 48000)):
        sf.write(tmp_path / (name + ".wav"), rng.normal(0, 0.02, rate * 3), rate, subtype="PCM_24")
    return Workspace(tmp_path)


def track(name, at):
    return dict(
        name=name,
        role="sfx",
        events=[
            dict(
                path=f"pool/{name}.wav",
                duration=0.15,
                at=at,
                fade_in=0.005,
                fade_out=0.01,
                offset=0.2,
                pan=-0.2,
                rate=1.2,
            )
        ],
    )


def plan(duration=2):
    return dict(
        duration=duration,
        tracks=[dict(name="Bed", role="music", events=[dict(path="base.wav", duration=duration, at=0)])],
    )


def snapshot(ws, data, folder="input"):
    target = ws.root / folder / "audio.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(data))
    return target.relative_to(ws.root).as_posix(), file_digest(target)


def layers():
    data = plan()
    data["tracks"] += [track("air", 0.85), track("hit", 1)]
    return data


def save(ws, data=None, selected=("hit", "air"), anchor=1):
    return save_sfx_recipe(ws, "Short contact", *snapshot(ws, data or layers()), list(selected), anchor)


def place(ws, entry, at=1.5, dest=None, prefix=""):
    return apply_sfx_recipe(
        ws, *snapshot(ws, dest or plan(), "dest"), entry["recipe_id"], entry["recipe_version"], at, prefix
    )


def test_gain_curves_effect_order_and_local_offsets(ws):
    data = layers()
    air = data["tracks"][1]
    air["envelope"] = [dict(at=0.8, db=-3), dict(at=1.2, db=0)]
    air["events"][0].update(
        envelope=[dict(at=0.03, db=-4)],
        reverse=True,
        tempo=0.91,
        pitch_semitones=-2,
        pan=dict(keys=[dict(at=0.0, value=-0.7), dict(at=1.0, value=0.7)]),
    )
    air["effects"] = [dict(kind="lowpass", id="a", cutoff_hz=4700), dict(kind="delay", id="b", delay_ms=42)]
    result = place(ws, save(ws, data))["plan"]["tracks"][1]
    assert [e["id"] for e in result["effects"]] == ["a", "b"]
    assert [p["at"] for p in result["envelope"]] == [1.3, 1.7]
    expected = AudioTimeline.model_validate(data).tracks[1].events[0].model_dump(mode="json")
    assert result["events"][0] == dict(expected, at=1.35)


def test_effect_clock_moves_with_cue(ws):
    data = layers()
    data["tracks"][1]["effects"] = [dict(id="d", kind="doppler", at_s=0.91)]
    result = place(ws, save(ws, data))["plan"]
    assert result["tracks"][1]["effects"][0]["at_s"] == 1.41


def test_normalized_filter_keys_transfer_to_longer_timeline(ws):
    data = layers()
    keys = [dict(at=0.0, value=500.0), dict(at=0.5, value=700.0), dict(at=1.0, value=1200.0)]
    data["tracks"][1]["effects"] = [dict(id="f", kind="lowpass", cutoff_hz=dict(keys=keys))]
    result = place(ws, save(ws, data), dest=plan(3))["plan"]
    timeline = AudioTimeline.model_validate(result)
    assert timeline.tracks[1].effects[0].cutoff_hz.value_at(0.5) == 700


def test_hard_boundary_on_curve_loss(ws):
    data = layers()
    keys = [dict(at=0.0, value=500.0), dict(at=1.0, value=1200.0)]
    data["tracks"][1]["effects"] = [dict(id="f", kind="lowpass", cutoff_hz=dict(keys=keys))]
    with pytest.raises(ValueError, match="automation"):
        place(ws, save(ws, data))


def test_render_translation_and_untouched_music(ws):
    def pcm(data):
        r = mix_audio(ws, AudioTimeline.model_validate(data))
        return sf.read(ws.root / r["master"])[0]

    baseline = pcm(plan())
    original = pcm(layers()) - baseline
    placed = pcm(place(ws, save(ws))["plan"]) - baseline
    assert np.max(abs(original)) > 0.01
    assert np.array_equal(placed[:48000], np.zeros_like(placed[:48000]))
    np.testing.assert_allclose(placed[24000:], original[:-24000], atol=2**-22)


def test_same_recipe_reuses_file_and_survives_restart(ws):
    first = save(ws)
    assert save(ws)["reused"]
    reopened = Workspace(ws.root)
    assert list_sfx_recipes(reopened, "CONTACT")["recipes"][0]["recipe_id"] == first["recipe_id"]
    assert place(reopened, first)["added"] == ["air", "hit"]


def test_find_by_layer_and_missing_query(ws):
    save(ws)
    assert len(list_sfx_recipes(ws, "air.wav")["recipes"]) == 1
    assert not list_sfx_recipes(ws, "missing")["recipes"]


def test_new_name_does_not_overwrite_source(ws):
    old = save(ws)
    new = save_sfx_recipe(ws, "Second", *snapshot(ws, layers()), ["air", "hit"], 1)
    assert old["recipe_id"] != new["recipe_id"]
    assert len(list_sfx_recipes(ws)["recipes"]) == 2


def test_collision_and_prefix(ws):
    entry = save(ws)
    with pytest.raises(ValueError, match="distinct"):
        place(ws, entry, dest=layers())
    assert place(ws, entry, dest=layers(), prefix="New ")["added"] == ["New air", "New hit"]


def test_tampered_source_same_length(ws):
    entry = save(ws)
    target = ws.root / "pool/hit.wav"
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 1
    target.write_bytes(data)
    with pytest.raises(ValueError, match="changed"):
        place(ws, entry)


def test_same_file_used_for_music_is_excluded(ws):
    data = layers()
    data["tracks"][0]["events"][0]["path"] = "pool/hit.wav"
    with pytest.raises(ValueError, match="non-SFX"):
        save(ws, data)


def test_reject_source_escape(ws):
    for path in (
        "../pool/hit.wav",
        "C:/pool/a.wav",
        "//host/pool/a.wav",
        "shared:sfx/../bad.wav",
        "pool/file:stream",
    ):
        with pytest.raises(ValueError, match="portable"):
            source_record(ws, path)


def test_reject_absolute_parent_even_within_workspace(ws):
    path, version = snapshot(ws, layers())
    with pytest.raises(ValueError, match="portable"):
        save_sfx_recipe(ws, "Test", str(ws.root / path), version, ["hit"], 1)


def test_preset_id_cannot_be_a_path(ws):
    with pytest.raises(ValueError, match="ID"):
        inspect_sfx_recipe(ws, "../recipe")


def test_stale_recipe_version(ws):
    entry = save(ws)
    with pytest.raises(ValueError, match="recipe version"):
        place(ws, dict(entry, recipe_version="stale"))


def test_corrupted_library_record_listed_separately(ws):
    entry = save(ws)
    f = next((ws.root / ".clipflow-library/sfx-recipes").glob("*.json"))
    f.write_text("{}")
    assert list_sfx_recipes(ws)["invalid_ids"] == [entry["recipe_id"]]


def test_generated_sound_replays_exactly(ws):
    report = synthesize_sfx(ws, SfxRecipe(kind="whoosh", seed=17, duration=0.17))
    data = layers()
    data["tracks"][1]["events"] = [dict(report["event"], at=0.8)]
    entry = save(ws, data)
    info = inspect_sfx_recipe(ws, entry["recipe_id"])
    noise = info["recipe"]["sources"][report["path"]]
    repeat = synthesize_sfx(ws, SfxRecipe.model_validate(noise["recipe"]))
    assert repeat["sha256"] == noise["sha256"]
    (ws.root / report["recipe_path"]).write_text(json.dumps(dict(noise["recipe"], seed=20)))
    assert inspect_sfx_recipe(ws, entry["recipe_id"])["source_issues"]


def test_dsp_provenance_and_changed_input(ws):
    from clipflow.core.contracts.sound.audio_effects import AudioDSP
    from clipflow.sound.dsp_library import apply_audio_dsp

    noise = synthesize_sfx(ws, SfxRecipe(kind="crackle", seed=12, duration=0.55))
    graph = AudioDSP.model_validate(
        dict(format="clipflow.audio-dsp/1", nodes=[dict(op="scale", source=0, factor=0.7)])
    )
    dsp = apply_audio_dsp(ws, noise["path"], graph, None, False)
    data = layers()
    data["tracks"][1]["events"][0]["path"] = dsp["output"]
    entry = save(ws, data)
    assert place(ws, entry)["added"] == ["air", "hit"]
    (ws.root / noise["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="DSP input"):
        place(ws, entry)


def test_dsp_requires_a_reproducible_graph(ws):
    from clipflow.core.contracts.sound.audio_effects import AudioDSP
    from clipflow.sound.dsp_library import apply_audio_dsp

    noise = synthesize_sfx(ws, SfxRecipe(kind="impact", duration=0.2))
    graph = AudioDSP.model_validate(
        dict(format="clipflow.audio-dsp/1", nodes=[dict(op="scale", source=0, factor=0.5)])
    )
    dsp = apply_audio_dsp(ws, noise["path"], graph, None, False)
    path = (ws.root / dsp["output"]).with_name("provenance.json")
    data = json.loads(path.read_text())
    data["recipe"]["nodes"][0]["factor"] = 0.1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="replay"):
        source_record(ws, dsp["output"])
