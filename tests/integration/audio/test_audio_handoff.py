"""Check audio revisions and project replay on local test signals."""

import json
import shutil
import subprocess
from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
import soundfile as sf

from clipflow.agent.project import render_project
from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.workspace import Workspace
from clipflow.sound.sound_timeline import mix_audio

RATE = 48000


def db(signal, reference):
    return 10 * np.log10(np.sum(signal ** 2) / np.sum(reference ** 2))


def signals(root):
    """Place independent nonmusical controls on two channels for differential checks."""
    rng = np.random.default_rng(505)
    tracks = []
    for role, at, duration, channel in [
        ("music", 0, 6, 0), ("ambience", 0, 6, 1), ("voice", 2, 2, 1), ("sfx", 3, .01, 0)
    ]:
        x = np.zeros((int(RATE * duration), 2))
        if role == "sfx":
            x[0, 0] = .15
        else:
            x[:, channel] = rng.uniform(-.04, .04, len(x))
        name = role + ".wav"
        sf.write(root / name, x, RATE, subtype="FLOAT")
        tracks.append(dict(name=role, role=role, events=[dict(path=name, at=at, duration=duration)]))
    return dict(duration=6, tracks=tracks)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_project_revision_lock_and_replay(tmp_path):
    pytest.importorskip("av")

    ws = Workspace(tmp_path)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "color=black:s=160x90:r=24:d=6", str(tmp_path / "base.mp4")], check=True)
    project = dict(width=160, height=90, fps=24, edit=dict(
        music_path="music.wav", music_start=0, music_end=6,
        clips=[dict(asset_path="base.mp4", source_start=0, source_end=6, timeline_start=0, timeline_end=6)],
        dialogue_overlays=[dict(asset_path="voice.wav", timeline_start=2, source_start=0, source_end=2)],
    ))

    def mix(plan):
        report = mix_audio(ws, AudioTimeline.model_validate(plan))
        assert report["samples"] == 6 * RATE and not report["premaster_over_fs"]
        assert all(not e["trimmed"] and not e["source_short"] for e in report["events"])
        return sf.read(tmp_path / report["master"])[0], report

    plan = signals(tmp_path)
    dry, _ = mix(plan)
    plan["tracks"][2]["events"][0]["duck_db"] = -6
    before, initial = mix(plan)
    assert db(before[2*RATE:3*RATE, 0], dry[2*RATE:3*RATE, 0]) == pytest.approx(-6, abs=.001)
    np.testing.assert_array_equal(before[:, 1], dry[:, 1])
    original = json.loads((tmp_path / initial["plan"]).read_bytes())
    expected = deepcopy(original)
    expected["tracks"][3]["gain_db"] = -3
    after, checked = mix(expected)
    no_click = deepcopy(expected)
    no_click["tracks"][3]["muted"] = True
    background, _ = mix(no_click)
    assert db(after - background, before - background) == pytest.approx(-3, abs=.001)
    np.testing.assert_array_equal(np.flatnonzero(np.any(before != after, axis=1)), [144000])
    assert json.loads((tmp_path / initial["plan"]).read_bytes()) == original
    restored, _ = mix(original)
    np.testing.assert_array_equal(restored, before)
    lock = checked["audio_lock"]
    assert lock["master_sha256"] == sha256((tmp_path / checked["master"]).read_bytes()).hexdigest()
    pre = render_project(ws, plan=project, audio_lock=lock, save_plan=True)
    assert render_project(ws, pre["plan"])["audio_lock"] == lock
    assert pre["total"] == 144 and len(pre["audio_tracks"]) == 4
    assert pre["replaced_audio"] == dict(music="music.wav", dialogue_events=1)
    partial = dict(duration=6, tracks=expected["tracks"][3:])
    warning = render_project(ws, plan=dict(project, audio=partial))
    assert any("no music track" in line for line in warning["compatibility"])
    assert any("no voice track" in line for line in warning["compatibility"])
    late = deepcopy(expected)
    late["tracks"][2]["events"][0]["at"] = 5
    warning = render_project(ws, plan=dict(project, audio=late))
    assert any("Event 0 on voice may be trimmed" in line for line in warning["compatibility"])
    with pytest.raises(ValueError, match="version conflict"):
        render_project(ws, plan=project, audio_lock=dict(lock, version="0" * 64))
    with pytest.raises(ValueError, match="differs from the checked plan"):
        render_project(ws, plan=dict(project, audio=plan), audio_lock=lock)
    rendered = render_project(ws, plan=project, render=True, audio_lock=lock)
    reopened = render_project(Workspace(tmp_path), plan=rendered["plan"], render=True)
    with pytest.raises(ValueError, match="already pins"):
        render_project(Workspace(tmp_path), plan=rendered["plan"], audio_lock=initial["audio_lock"])
    for result in (rendered, reopened):
        assert result["audio_lock"] == lock
        assert result["editable_audio"]["state"] == "rendered"
        assert result["editable_audio"]["path"] == result["mix"]["plan"]
        assert result["editable_audio"]["version"] == result["mix"]["audio_lock"]["version"]
        assert result["mix"]["audio_lock"]["master_sha256"] == lock["master_sha256"]
        assert json.loads((tmp_path / result["plan"]).read_bytes())["audio"] == expected
        assert (tmp_path / result["output"]).is_file()
    sf.write(tmp_path / "voice.wav", np.zeros((2 * RATE, 2)), RATE, subtype="FLOAT")
    with pytest.raises(ValueError, match="differs from the checked master"):
        render_project(Workspace(tmp_path), plan=rendered["plan"], render=True)
    assert len(list(tmp_path.glob("output/mcp/project-*/preview.mp4"))) == 2
