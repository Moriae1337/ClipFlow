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
