import numpy as np
import soundfile

from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.rendering.voice_levels import MAX_VOICE_GAIN, fitted_gains, measure_voice_levels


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


def test_a_line_quiet_at_the_gain_ceiling_gets_a_deeper_music_duck():
    from clipflow.rendering.voice_levels import MIN_MUSIC_DUCK, deeper_ducks

    levels = [dict(voice_db=-20, music_db=-24), dict(voice_db=-20, music_db=-18), dict(voice_db=-20, music_db=-5)]
    ducks = deeper_ducks([MAX_VOICE_GAIN, MAX_VOICE_GAIN, MAX_VOICE_GAIN], levels)
    assert ducks[0] == round(0.325 * 10 ** (-4 / 20), 3)  # 4 dB short: music 4 dB lower under it
    assert ducks[2] == MIN_MUSIC_DUCK  # never deeper than the floor
    assert deeper_ducks([1.0], [levels[0]]) == [None]  # gain still has room: no deeper duck


def test_only_a_line_with_its_own_duck_changes_the_music_filter():
    from clipflow.rendering.commands import _music_duck_filter

    plan = EditPlan(
        music_path="m.wav", music_start=0, music_end=10,
        clips=[TimelineClip(asset_path="v.mp4", source_start=0, source_end=10, timeline_start=0, timeline_end=10)],
        dialogue_overlays=[DialogueOverlay(asset_path="a.wav", source_start=0, source_end=1, timeline_start=1),
                           DialogueOverlay(asset_path="b.wav", source_start=0, source_end=1, timeline_start=5)],
    )
    default = _music_duck_filter(plan)
    assert default.startswith("volume='1-0.675*max(")
    deeper = plan.model_copy(update={"dialogue_overlays": [
        plan.dialogue_overlays[0], plan.dialogue_overlays[1].model_copy(update={"music_duck": 0.1})]})
    assert "0.675*min(" in _music_duck_filter(deeper) and "0.900*min(" in _music_duck_filter(deeper)


def test_a_voice_under_a_very_loud_drop_still_clears_the_music(tmp_path):
    from clipflow.rendering.voice_levels import fit_voice_mix

    rate, rng = 44100, np.random.default_rng(1)
    music, voice = tmp_path / "music.wav", tmp_path / "voice.wav"
    soundfile.write(music, (0.9 * rng.standard_normal(rate * 4)).clip(-1, 1), rate)
    t = np.arange(int(rate * 1.5)) / rate
    soundfile.write(voice, 0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2, rate)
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
    assert mix["gains"] == [MAX_VOICE_GAIN] and mix["ducks"][0] is not None
    assert after["voice_db"] - after["music_db"] >= 6.0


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
