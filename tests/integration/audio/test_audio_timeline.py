"""Matched checks for editable audio and stream-copy publication."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.application.editing.audio_timeline import mix_audio
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_timeline import AudioEvent, AudioTimeline, AudioTrack
from clipflow.rendering.audio_timeline import mix_timeline

RATE = 48000


def track(role, path, **params):
    return AudioTrack(name=role, role=role, events=[AudioEvent(path=path, **params)])


def mix(*tracks):
    def read(path, offset, duration):
        size = round(duration * RATE)
        data = np.zeros((size, 2), np.float32)
        if path == "impulse":
            data[RATE // 4] = 1
        elif path == "original":
            data[:, 0] = 0.5
        elif path == "music":
            data[:, 1] = 0.25
        return data

    return mix_timeline(AudioTimeline(duration=1, tracks=list(tracks)), read)[0]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_event_pitch_and_tempo_are_independent():
    if b"rubberband" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"]):
        pytest.skip("Needs FFmpeg rubberband")
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE)
    stereo = np.column_stack((tone, tone)).astype(np.float32)
    voice = track("voice", "tone", at=0, duration=1, pitch_semitones=12, tempo=1.25)
    audio, reports = mix_timeline(AudioTimeline(duration=1, tracks=[voice]), lambda *_: stereo)
    assert reports[0]["end_exclusive"] == 38400
    assert not reports[0]["source_short"] and not reports[0]["trimmed"]
    spectrum = np.abs(np.fft.rfft(audio[9600:33600, 0]))
    assert np.argmax(spectrum) * 2 == pytest.approx(880, abs=2)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_event_pitch_keys_follow_playback_at_changed_tempo():
    if b"rubberband" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"]):
        pytest.skip("Needs FFmpeg rubberband")
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)
    stereo = np.column_stack((tone, tone)).astype(np.float32)
    pitch = dict(keys=[dict(at=0, value=0, hold=True), dict(at=.5, value=-5), dict(at=1, value=-5)])
    voice = track("voice", "tone", at=0, duration=2, pitch_semitones=pitch, tempo=1.25)
    audio, reports = mix_timeline(AudioTimeline(duration=2, tracks=[voice]), lambda *_: stereo)
    assert reports[0]["end_exclusive"] == 76800
    for start, hz in [(4800, 440), (48000, 330)]:
        spectrum = np.abs(np.fft.rfft(audio[start:start + RATE // 2, 0]))
        assert np.argmax(spectrum) * 2 == pytest.approx(hz, abs=2)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_tempo_ramp_stretches_intervals_without_retuning():
    if b"rubberband" not in subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"]):
        pytest.skip("Needs FFmpeg rubberband")
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(4 * RATE) / RATE)
    stereo = np.column_stack((tone, tone)).astype(np.float32)
    stereo[2 * RATE:, :] = 0
    tempo = dict(keys=[dict(at=0, value=.75), dict(at=1, value=1.5)])
    music = track("music", "tone", at=0, duration=4, tempo=tempo)
    audio, reports = mix_timeline(AudioTimeline(duration=4, tracks=[music]), lambda *_: stereo)
    # Integral of 1 / (0.75 + 0.75 * t / 4) over the full clip and its first half.
    assert reports[0]["end_exclusive"] == round(4 * RATE * np.log(2) / .75)
    last = np.flatnonzero(np.abs(audio[:, 0]) > .05)[-1]
    assert last == pytest.approx(4 * RATE * np.log(1.5) / .75, abs=.05 * RATE)
    spectrum = np.abs(np.fft.rfft(audio[RATE:RATE + RATE // 2, 0]))
    assert np.argmax(spectrum) * 2 == pytest.approx(440, abs=2)


def test_pan_follows_full_event_even_when_timeline_trims_it():
    pan = dict(keys=[dict(at=0, value=-1), dict(at=.5, value=0), dict(at=.75, value=1), dict(at=1, value=1)])
    bus = track("sfx", "sweep", at=.25, duration=1, pan=pan)
    stereo = np.full((RATE, 2), .25, dtype=np.float32)
    audio, _ = mix_timeline(AudioTimeline(duration=1, tracks=[bus]), lambda *_: stereo)
    sweep = audio[RATE // 4:]
    np.testing.assert_allclose(sweep[0], [.25 * np.sqrt(2), 0])
    np.testing.assert_allclose(sweep[RATE // 2], [.25, .25])
    assert sweep[-1, 1] > sweep[-1, 0]
    np.testing.assert_allclose(np.sum(sweep**2, axis=1), .125, atol=1e-7)


def test_peak_ablation():
    for anchor, expected in [("start", 36000), ("peak", 24000)]:
        bus = track("sfx", "impulse", at=0.5, duration=0.5, anchor=anchor)
        assert np.argmax(mix(bus)[:, 0]) == expected


def test_duck_and_blend_ablation():
    music = track("music", "music", at=0, duration=1)
    voice = track("voice", "original", at=0.25, duration=0.5, duck_db=-9, stem="stem", blend=0.5)
    both = mix(music, voice)
    voice.events[0].duck_db = 0
    dry = mix(music, voice)
    voice.events[0].blend = 0
    original = mix(music, voice)
    assert both[24000, 0] / original[24000, 0] == pytest.approx(0.5)
    assert 20 * np.log10(both[24000, 1] / dry[24000, 1]) == pytest.approx(-9, abs=0.05)
    assert both[0, 1] == both[-1, 1] == 0.25
    assert not both[:12000, 0].any() and not both[36000:, 0].any()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_sidechain_uses_post_gain_voice_and_recovers_in_silence():
    music = track("music", "music", at=0, duration=1)
    voice = track("voice", "original", at=.25, duration=.5)
    voice.gain_db = -6
    dry = mix(music, voice)
    linked = AudioTrack(**{**music.model_dump(), "effects": [
        dict(kind="compressor", id="duck", sidechain_track="voice", threshold_db=-24, ratio=4)
    ]})
    wet = mix(linked, voice)
    np.testing.assert_array_equal(wet[:, 0], dry[:, 0])
    assert 20 * np.log10(wet[24000, 1] / dry[24000, 1]) == pytest.approx(-8.985, abs=.01)
    assert wet[0, 1] == wet[-1, 1] == .25
    voice.muted = True
    np.testing.assert_array_equal(mix(linked, voice), mix(music))


def test_automation_and_overlaps():
    bus = track(
        "music",
        "music",
        at=0,
        duration=1,
        fade_in=0.01,
        fade_out=0.01,
        envelope=[dict(at=0, db=0), dict(at=1, db=-12)],
    )
    bus.events *= 26
    out = mix(bus)
    assert out[0, 1] == out[-1, 1] == 0
    assert out[24000, 1] == pytest.approx(26 * 0.25 * 10 ** (-6 / 20))
    bus.muted = True
    assert not mix(bus).any()
    with pytest.raises(ValueError, match="increasing"):
        track("sfx", "x", at=0, duration=1, envelope=[dict(at=0.2, db=0), dict(at=0.1, db=1)])


def test_excess_intervals():
    from clipflow.rendering.audio_timeline import _excess

    pcm = np.array([[1.1, 0], [0, -2], [1, -1], [0, 0], [2, 2]])
    result = _excess(pcm)
    assert result["premaster_over_fs"] == 3
    assert result["excess_intervals"] == [[0, 2], [4, 5]]
    assert _excess(np.tile(pcm, (110, 1)))["excess_truncated"]


def test_preserve_video_audio(monkeypatch, tmp_path):
    from clipflow.application.editing.audio_timeline import _video_mix
    from clipflow.application.sources import inventory

    video = "cut.mp4"
    source = tmp_path / video
    paths = {"hit.wav": tmp_path / "hit.wav"}
    hit = track("sfx", "hit.wav", at=.1, duration=.2)
    plan = AudioTimeline(duration=1, tracks=[hit])
    monkeypatch.setattr(inventory, "probe_audio_streams", lambda _: [{}])
    kept, action = _video_mix(plan, video, source, paths, None)
    assert action == "added" and len(plan.tracks) == 1
    assert kept.tracks[0].events[0].path == video
    assert _video_mix(kept, video, source, paths, None)[1] == "in_plan"
    kept.tracks[0].muted = True
    with pytest.raises(ValueError, match="replacement_reason"):
        _video_mix(kept, video, source, paths, None)
    assert _video_mix(kept, video, source, paths, "Intentional silence")[1] == "explicit"
    with pytest.raises(ValueError):
        _video_mix(plan, video, source, paths, " ")
    monkeypatch.setattr(inventory, "probe_audio_streams", lambda _: [{}, {}])
    with pytest.raises(ValueError, match="select_source_audio"):
        _video_mix(plan, video, source, paths, None)
    monkeypatch.setattr(inventory, "probe_audio_streams", lambda _: [])
    assert _video_mix(plan, video, source, paths, None)[1] == "silent_video"


def test_audio_containment(tmp_path):
    with pytest.raises(ValueError, match="inside"):
        mix_audio(
            Workspace(tmp_path),
            AudioTimeline(duration=1, tracks=[track("music", "../unsafe.wav", at=0, duration=1)]),
        )


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Needs FFmpeg")
def test_mcp_remix(tmp_path):
    pytest.importorskip("mcp")
    import anyio

    from clipflow.interfaces.mcp.tools import create_server

    sf.write(tmp_path / "tone.wav", np.sin(np.arange(RATE) * 2 * np.pi * 400 / RATE) * 0.25, RATE)
    original = tmp_path / "video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=24:duration=1",
            "-c:v",
            "libx264",
            str(original),
        ],
        check=True,
        timeout=20,
    )
    plan = AudioTimeline(duration=1, tracks=[track("voice", "tone.wav", at=-0.1, duration=1)])

    def packets(path):
        return subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "hash", "-"],
            timeout=30,
        )

    async def run():
        server = create_server(SimpleNamespace(workspace=Workspace(tmp_path)))
        result = await server.call_tool(
            "mix_audio", dict(plan=plan.model_dump(mode="json"), video=original.name)
        )
        report = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
        assert report["events"][0]["trimmed"]
        assert sf.info(tmp_path / report["master"]).frames == RATE
        assert packets(original) == packets(tmp_path / report["output"])
        assert report["encoded"]["peak_dbtp"] < 0
        assert report["encoded"]["lufs"] is not None
        assert AudioTimeline.model_validate_json((tmp_path / report["plan"]).read_bytes()) == plan

    anyio.run(run)
