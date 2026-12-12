import numpy as np
import pytest
import soundfile

from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.rendering.voice_levels import MAX_VOICE_GAIN, fitted_gains, measure_voice_levels

pytestmark = pytest.mark.core


def test_only_quiet_lines_are_lifted_and_never_past_the_ceiling():
    levels = [dict(voice_db=-20, music_db=-24), dict(voice_db=-20, music_db=-30),
              dict(voice_db=-20, music_db=-10), dict(voice_db=-180, music_db=-20)]
    gains = fitted_gains([0.75] * 4, levels)
    assert gains[0] == round(0.75 * 10 ** (4 / 20), 3)  # 4 dB short of the 8 dB target
    assert gains[1] == 0.75  # already 10 dB over: never lowered
    assert gains[2] == MAX_VOICE_GAIN
    assert gains[3] == 0.75  # silence cannot be fitted


def test_a_voice_under_a_loud_chorus_ends_up_clearly_over_it(tmp_path):
    rate, rng = 44100, np.random.default_rng(0)
    music, voice = tmp_path / "music.wav", tmp_path / "voice.wav"
    soundfile.write(music, 0.5 * rng.standard_normal(rate * 4).clip(-2, 2) / 2, rate)
    t = np.arange(int(rate * 1.5)) / rate
    soundfile.write(voice, 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2, rate)
    plan = EditPlan(
        music_path=str(music), music_start=0, music_end=4,
        clips=[TimelineClip(asset_path=str(music), source_start=0, source_end=4, timeline_start=0, timeline_end=4)],
        dialogue_overlays=[DialogueOverlay(asset_path=str(voice), source_start=0, source_end=1.5,
                                           timeline_start=1.0, gain=0.75)],
    )
    before = measure_voice_levels(plan)[0]
    gains = fitted_gains([0.75], [before])
    lifted = plan.model_copy(update={"dialogue_overlays": [plan.dialogue_overlays[0].model_copy(update={"gain": gains[0]})]})
    after = measure_voice_levels(lifted)[0]
    assert gains[0] > 0.75
    assert after["voice_db"] - after["music_db"] > before["voice_db"] - before["music_db"]
    assert after["voice_db"] - after["music_db"] >= 7.5


def test_an_unmixable_plan_keeps_its_gains(tmp_path):
    plan = EditPlan(
        music_path=str(tmp_path / "missing.wav"), music_start=0, music_end=2,
        clips=[TimelineClip(asset_path="x.mp4", source_start=0, source_end=2, timeline_start=0, timeline_end=2)],
        dialogue_overlays=[],
    )
    assert measure_voice_levels(plan) is None


def test_music_dips_softly_and_holds_through_short_pauses():
    from clipflow.rendering.commands import _duck_spans, _music_duck_filter

    overlay = lambda start, length, duck=None: DialogueOverlay(asset_path="a.wav", source_start=0, source_end=length,
                                                               timeline_start=start, music_duck=duck)
    clip = [TimelineClip(asset_path="v.mp4", source_start=0, source_end=20, timeline_start=0, timeline_end=20)]
    plan = EditPlan(music_path="m.wav", music_start=0, music_end=20, clips=clip,
                    dialogue_overlays=[overlay(5, 1), overlay(0, 2), overlay(3, 1, 0.5), overlay(10, 1)])
    # Live ichimaru 2026-12-10: five dips under close lines pumped; a pause under 2 s keeps one dip.
    assert _duck_spans(plan) == [(0.0, 6.0, 0.5), (10.0, 11.0, 0.631)]
    music = _music_duck_filter(plan)
    assert music.startswith("volume='1-max(0.500*(0.5-0.5*cos(PI*min(clip((t+0.400)/0.4,0,1),clip((7.200-t)/1.2")
    assert "acrossover=split=300 4000[duck_low][duck_voice][duck_high];[duck_voice]volume='1-max(" in music
    assert music.endswith("[duck_low][duck_band][duck_high]amix=inputs=3:normalize=0,")
    flat = plan.model_copy(update={"dialogue_overlays": [o.model_copy(update={"music_duck": 1.0})
                                                         for o in plan.dialogue_overlays]})
    assert _music_duck_filter(flat) == ""  # duck_db=0 leaves the music as it is


def test_duck_db_is_bounded_and_quiet_lines_get_a_note_not_a_deeper_dip():
    from clipflow.rendering.voice_levels import duck_gain, quiet_notes

    assert duck_gain(-4) == 0.631 and duck_gain(0) == 1.0 and duck_gain(-12) == 0.251
    for bad in (1, -13):
        with pytest.raises(ValueError, match="duck_db must be 0 to -12 dB"):
            duck_gain(bad)
    levels = [dict(voice_band_db=-20, music_band_db=-23.2), dict(voice_band_db=-20, music_band_db=-30)]
    assert quiet_notes(levels, -4) == []  # 3.2 dB clears the 3 dB mark
    levels[0]["music_band_db"] = -22.2
    assert quiet_notes(levels, -4) == ["line 0 sits 2.2 dB over the music; pass duck_db=-6 if it is hard to hear"]
    assert quiet_notes(levels, -11)[0].endswith("pass duck_db=-12 if it is hard to hear")


def test_a_voice_under_a_very_loud_drop_is_lifted_without_ducking_deeper(tmp_path):
    from clipflow.rendering.voice_levels import fit_voice_mix

    rate, rng = 44100, np.random.default_rng(1)
    music, voice = tmp_path / "music.wav", tmp_path / "voice.wav"
    soundfile.write(music, (0.9 * rng.standard_normal(rate * 4)).clip(-1, 1), rate)
    t = np.arange(int(rate * 1.5)) / rate
    soundfile.write(voice, 0.3 * np.sin(2 * np.pi * 800 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2, rate)
    plan = EditPlan(
        music_path=str(music), music_start=0, music_end=4,
        clips=[TimelineClip(asset_path=str(music), source_start=0, source_end=4, timeline_start=0, timeline_end=4)],
        dialogue_overlays=[DialogueOverlay(asset_path=str(voice), source_start=0, source_end=1.5,
                                           timeline_start=1.0, gain=0.75)],
    )
    before = measure_voice_levels(plan)[0]
    mix = fit_voice_mix(plan)
    after = mix["levels"][0]
    assert before["voice_db"] < before["music_db"]  # buried under the drop at the base gain
    # The voice is lifted to the ceiling; the music keeps its soft dip instead of a deeper one.
    assert mix["gains"] == [MAX_VOICE_GAIN] and mix["ducks"] == [None]
    assert after["voice_db"] > before["voice_db"] and "voice_band_db" in after
    assert mix_with(fit_voice_mix(plan, -12)) > mix_with(mix)


def mix_with(mix):
    level = mix["levels"][0]
    return level["voice_band_db"] - level["music_band_db"]


def test_a_line_ends_where_its_voice_actually_fades(tmp_path):
    from clipflow.rendering.voice_levels import audible_tail

    rate = 44100
    t = np.arange(int(2.0 * rate)) / rate
    tone = 0.5 * np.sin(2 * np.pi * 220 * t)
    # Live 632845b9: the voice ran on after the transcript's word end; here it sounds until 1.4 s.
    fading = np.where(t < 1.4, tone, 0.0)
    path = tmp_path / "fading.wav"
    soundfile.write(path, fading, rate)
    assert abs(audible_tail(path, 0.2, 1.0) - 0.4) < 0.05

    # Speech that runs on with no pause is another line; the end stays where it was.
    running = tmp_path / "running.wav"
    soundfile.write(running, tone, rate)
    assert audible_tail(running, 0.2, 1.0) == 0.0



def test_a_buried_line_dips_deeper_under_itself_alone_down_to_the_floor():
    from clipflow.rendering.voice_levels import buried_ducks

    levels = [dict(voice_band_db=-20, music_band_db=-18.2), dict(voice_band_db=-20, music_band_db=-30),
              dict(voice_band_db=-20, music_band_db=-5)]
    ducks = buried_ducks([None, None, None], levels, 0.631)
    # -1.8 dB is 4.8 dB short; the band dips twice, so the broad dip deepens by 2.4 dB.
    assert ducks[0] == round(0.631 * 10 ** (-4.8 / 40), 3) and ducks[1] is None
    assert ducks[2] == round(10 ** (-8 / 20), 3)  # never past -8 dB
    assert buried_ducks([0.2], [levels[0]], 0.631) == [0.2]  # a deeper dip asked for stays
    assert buried_ducks([None], [dict(voice_band_db=-20, music_band_db=-22.99)], 0.631) == [None]  # unheard change
