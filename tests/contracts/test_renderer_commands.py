"""Fake-clock command checks without media probing or FFmpeg execution."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.core.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.editing.project import preview as renderer
from clipflow.picture.rendering import commands
from clipflow.picture.rendering.frame_timeline import SourceVideoClock


def clip(path="video.mp4", source=0, start=2, duration=1):
    return TimelineClip(asset_path=path, source_start=source, source_end=source + duration,
                        timeline_start=start, timeline_end=start + duration)


def plan_case(case):
    plan = EditPlan(music_path="music.wav", music_start=2, music_end=3, clips=[clip()])
    if case != "single":
        plan.music_end = 6
        plan.clips = [clip("second.mp4", 1.25, 4, .75), clip("video.mp4", .1, 2.25, .5),
                      clip("video.mp4", 2, 3, .5)]
    if case == "overlays":
        plan.dialogue_overlays = [
            DialogueOverlay(asset_path="voice.wav", source_start=.05, source_end=.55,
                            timeline_start=2.123, gain=1.2),
            DialogueOverlay(asset_path="voice2.wav", source_start=0, source_end=.02,
                            timeline_start=1.9, gain=.8),
        ]
    return plan


@pytest.mark.parametrize("case", ["single", "gaps", "overlays"])
def test_picture_inputs_are_independent_of_the_mix(case, tmp_path, monkeypatch):
    plan = plan_case(case)
    clocks = {"video.mp4": SourceVideoClock(Fraction(7, 3)),
              "second.mp4": SourceVideoClock(Fraction(1001, 30000))}
    output = str(tmp_path / "uncreated" / "preview.mp4")

    def forbidden(*args, **kwargs):
        pytest.fail("Pure command construction performed I/O")

    monkeypatch.setattr(renderer.SourceVideoClock, "from_source", forbidden)
    monkeypatch.setattr(renderer.subprocess, "run", forbidden)
    monkeypatch.setattr(renderer.os, "makedirs", forbidden)
    picture = commands.build_preview_command(plan, output, clocks, 640, 360, 24)
    parts, frames = commands.preview_video_parts(plan, 640, 360, 24)
    seeks = [clocks[c.asset_path].seek_timestamp(c.source_start) for c in plan.clips]
    assert [picture[i+1] for i, arg in enumerate(picture) if arg == "-ss"] == seeks
    assert [picture[i+1] for i, arg in enumerate(picture) if arg == "-i"] == [c.asset_path for c in plan.clips]
    assert "-an" in picture and frames == (24 if case == "single" else 96)
    preview = commands.assemble_preview_command(plan, output, 640, 360, 24, parts, frames, seeks, master="mix.wav")
    assert preview.count("-i") == len(plan.clips) + 1
    assert "mix.wav" in preview and f"{len(plan.clips)}:a:0" in preview
    assert picture[picture.index("-filter_complex")+1] == preview[preview.index("-filter_complex")+1]
    assert not Path(output).parent.exists()


def test_pure_builder_preserves_validation(subtests):
    plan = plan_case("single")
    clocks = {"video.mp4": SourceVideoClock(Fraction(0)), "second.mp4": SourceVideoClock(Fraction(0))}
    for message, changes, options in (
        ("dimensions must be positive", {}, dict(scale_width=0)),
        ("fps must be positive", {}, dict(fps=0)),
        ("Music window must contain", dict(music_end=2), {}),
        ("starts before", dict(clips=[clip(start=1.9)]), {}),
        ("ends after", dict(clips=[clip(start=2.1)]), {}),
        ("Overlapping", dict(clips=[clip(duration=.6), clip(start=2.5, duration=.4)]), {}),
        ("shorter than one preview frame", dict(clips=[clip(duration=.001)]), {}),
    ):
        invalid = plan.model_copy(update=changes)
        with subtests.test(problem=message), pytest.raises(ValueError, match=message):
            commands.build_preview_command(invalid, "preview.mp4", clocks, **options)


@pytest.mark.parametrize("returncode,stderr", [(0, "\n warning detail\n"), (7, "decode failed\n")])
def test_render_preserves_execution_diagnostics(returncode, stderr, tmp_path, monkeypatch, caplog):
    plan = plan_case("single")
    monkeypatch.setattr(renderer.SourceVideoClock, "from_source",
                        lambda path: SourceVideoClock(Fraction(0)))

    def run(command, **kwargs):
        Path(command[-1]).write_bytes(b"rendered")
        return SimpleNamespace(returncode=returncode, stderr=stderr)
    monkeypatch.setattr(renderer.subprocess, "run", run)
    output = str(tmp_path / "preview.mp4")
    if returncode:
        with pytest.raises(RuntimeError, match="exit code 7:\\ndecode failed"):
            renderer.render_picture(plan, output, 640, 360, 24)
    else:
        assert renderer.render_picture(plan, output, 640, 360, 24) == str(Path(output).resolve())
        assert "FFmpeg completed with 1 diagnostic lines:  warning detail" in caplog.text
