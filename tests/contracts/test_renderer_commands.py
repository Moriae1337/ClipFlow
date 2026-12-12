"""Fake-clock command checks without media probing or FFmpeg execution."""

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.contracts.plan import DialogueOverlay, EditPlan, TimelineClip
from clipflow.rendering import commands, renderer
from clipflow.rendering import timeline as frame_timeline
from clipflow.rendering.source_clock import SourceVideoClock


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


# Captured from the pre-extraction renderer using the fake clocks below.
SAVED_COMMANDS = {'single': ['ffmpeg',
            '-hide_banner',
            '-loglevel',
            'warning',
            '-nostats',
            '-y',
            '-seek_timestamp',
            '1',
            '-ss',
            '2.333333333',
            '-t',
            '1.000000',
            '-i',
            'video.mp4',
            '-i',
            'music.wav',
            '-filter_complex',
            '[0:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=1.041667,trim=end_frame=24,setpts=N/(24*TB)[v0];[v0]null[outv];[1:a]atrim=start=2.000000:end=3.000000,asetpts=PTS-STARTPTS,aresample=44100,aformat=channel_layouts=stereo[music];[music]afade=t=out:st=0.750:d=0.250[outa]',
            '-map',
            '[outv]',
            '-map',
            '[outa]',
            '-r',
            '24',
            '-frames:v',
            '24',
            '-c:v',
            'libx264',
            '-pix_fmt',
            'yuv420p',
            '-preset',
            'fast',
            '-crf',
            '22',
            '-c:a',
            'aac',
            '-ar',
            '44100',
            '-ac',
            '2',
            '-b:a',
            '192k',
            '-movflags',
            '+faststart'],
 'gaps': ['ffmpeg',
          '-hide_banner',
          '-loglevel',
          'warning',
          '-nostats',
          '-y',
          '-seek_timestamp',
          '1',
          '-ss',
          '1.283366667',
          '-t',
          '0.750000',
          '-i',
          'second.mp4',
          '-seek_timestamp',
          '1',
          '-ss',
          '2.433333333',
          '-t',
          '0.500000',
          '-i',
          'video.mp4',
          '-seek_timestamp',
          '1',
          '-ss',
          '4.333333333',
          '-t',
          '0.500000',
          '-i',
          'video.mp4',
          '-i',
          'music.wav',
          '-filter_complex',
          'color=c=black:s=640x360:r=24,trim=end_frame=6,setpts=N/(24*TB)[v0];[1:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=0.541667,trim=end_frame=12,setpts=N/(24*TB)[v1];color=c=black:s=640x360:r=24,trim=end_frame=6,setpts=N/(24*TB)[v2];[2:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=0.541667,trim=end_frame=12,setpts=N/(24*TB)[v3];color=c=black:s=640x360:r=24,trim=end_frame=12,setpts=N/(24*TB)[v4];[0:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=0.791667,trim=end_frame=18,setpts=N/(24*TB)[v5];color=c=black:s=640x360:r=24,trim=end_frame=30,setpts=N/(24*TB)[v6];[v0][v1][v2][v3][v4][v5][v6]concat=n=7:v=1:a=0[joined];[joined]trim=end_frame=96,setpts=N/(24*TB)[outv];[3:a]atrim=start=2.000000:end=6.000000,asetpts=PTS-STARTPTS,aresample=44100,aformat=channel_layouts=stereo[music];[music]afade=t=out:st=3.500:d=0.500[outa]',
          '-map',
          '[outv]',
          '-map',
          '[outa]',
          '-r',
          '24',
          '-frames:v',
          '96',
          '-c:v',
          'libx264',
          '-pix_fmt',
          'yuv420p',
          '-preset',
          'fast',
          '-crf',
          '22',
          '-c:a',
          'aac',
          '-ar',
          '44100',
          '-ac',
          '2',
          '-b:a',
          '192k',
          '-movflags',
          '+faststart'],
 'overlays': ['ffmpeg',
              '-hide_banner',
              '-loglevel',
              'warning',
              '-nostats',
              '-y',
              '-seek_timestamp',
              '1',
              '-ss',
              '1.283366667',
              '-t',
              '0.750000',
              '-i',
              'second.mp4',
              '-seek_timestamp',
              '1',
              '-ss',
              '2.433333333',
              '-t',
              '0.500000',
              '-i',
              'video.mp4',
              '-seek_timestamp',
              '1',
              '-ss',
              '4.333333333',
              '-t',
              '0.500000',
              '-i',
              'video.mp4',
              '-i',
              'music.wav',
              '-i',
              'voice.wav',
              '-i',
              'voice2.wav',
              '-filter_complex',
              'color=c=black:s=640x360:r=24,trim=end_frame=6,setpts=N/(24*TB)[v0];[1:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=0.541667,trim=end_frame=12,setpts=N/(24*TB)[v1];color=c=black:s=640x360:r=24,trim=end_frame=6,setpts=N/(24*TB)[v2];[2:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=0.541667,trim=end_frame=12,setpts=N/(24*TB)[v3];color=c=black:s=640x360:r=24,trim=end_frame=12,setpts=N/(24*TB)[v4];[0:v]setpts=PTS-STARTPTS,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24:start_time=0,tpad=stop_mode=clone:stop_duration=0.791667,trim=end_frame=18,setpts=N/(24*TB)[v5];color=c=black:s=640x360:r=24,trim=end_frame=30,setpts=N/(24*TB)[v6];[v0][v1][v2][v3][v4][v5][v6]concat=n=7:v=1:a=0[joined];[joined]trim=end_frame=96,setpts=N/(24*TB)[outv];[3:a]atrim=start=2.000000:end=6.000000,asetpts=PTS-STARTPTS,volume=\'1-0.369*(0.5-0.5*cos(PI*min(clip((t+0.400)/0.4,0,1),clip((1.823-t)/1.2,0,1))))\':eval=frame,acrossover=split=300 4000[duck_low][duck_voice][duck_high];[duck_voice]volume=\'1-0.369*(0.5-0.5*cos(PI*min(clip((t+0.400)/0.4,0,1),clip((1.823-t)/1.2,0,1))))\':eval=frame[duck_band];[duck_low][duck_band][duck_high]amix=inputs=3:normalize=0,aresample=44100,aformat=channel_layouts=stereo[music];[4:a]atrim=start=0.050:end=0.550,asetpts=PTS-STARTPTS,highpass=f=90,lowpass=f=10000,dynaudnorm=f=150:g=9,volume=1.200,afade=t=in:st=0:d=0.035,afade=t=out:st=0.440:d=0.06,adelay=123|123,aresample=44100,aformat=channel_layouts=stereo[dialogue0];[5:a]atrim=start=0.000:end=0.020,asetpts=PTS-STARTPTS,highpass=f=90,lowpass=f=10000,dynaudnorm=f=150:g=9,volume=0.800,afade=t=in:st=0:d=0.035,afade=t=out:st=0.000:d=0.06,adelay=0|0,aresample=44100,aformat=channel_layouts=stereo[dialogue1];[music][dialogue0][dialogue1]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95:level=false:latency=1,afade=t=out:st=3.500:d=0.500[outa]',
              '-map',
              '[outv]',
              '-map',
              '[outa]',
              '-r',
              '24',
              '-frames:v',
              '96',
              '-c:v',
              'libx264',
              '-pix_fmt',
              'yuv420p',
              '-preset',
              'fast',
              '-crf',
              '22',
              '-c:a',
              'aac',
              '-ar',
              '44100',
              '-ac',
              '2',
              '-b:a',
              '192k',
              '-movflags',
              '+faststart']}


def capture_command(module, plan, output, monkeypatch, clocks, **options):
    commands = []
    monkeypatch.setattr(module.SourceVideoClock, "from_source", clocks.__getitem__)
    def run(command, **kwargs):
        # The graph travels in a file; inline it again so the golden commands stay exact.
        assert "-filter_complex" not in command
        at = command.index("-/filter_complex")
        graph = Path(command[at + 1]).read_text(encoding="utf-8")
        commands.append(command[:at] + ["-filter_complex", graph] + command[at + 2:])
        Path(command[-1]).write_bytes(b"rendered")
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(module.subprocess, "run", run)
    result = module.render_preview(plan, output, **options)
    assert result == str(Path(output).resolve())
    return commands[0]


@pytest.mark.parametrize("case", ["single", "gaps", "overlays"])
def test_pure_command_matches_saved_renderer(case, tmp_path, monkeypatch):
    plan = plan_case(case)
    clocks = {"video.mp4": SourceVideoClock(Fraction(7, 3)),
              "second.mp4": SourceVideoClock(Fraction(1001, 30000))}
    output = str(tmp_path / "uncreated" / "preview.mp4")
    expected = SAVED_COMMANDS[case] + [output]
    builder = getattr(commands, "build_preview_command", None)
    assert callable(builder), "Command construction must be available without probing or execution"
    def forbidden(*args, **kwargs):
        pytest.fail("Pure command construction performed I/O")
    monkeypatch.setattr(renderer.SourceVideoClock, "from_source", forbidden)
    monkeypatch.setattr(renderer.subprocess, "run", forbidden)
    monkeypatch.setattr(renderer.os, "makedirs", forbidden)
    assert builder(plan, output, clocks, scale_width=640, scale_height=360, fps=24) == expected
    assert not Path(output).parent.exists()


@pytest.mark.parametrize("case", ["single", "gaps", "overlays"])
def test_public_render_preserves_encoding_command_with_a_staged_output(case, tmp_path, monkeypatch):
    plan = plan_case(case)
    clocks = {"video.mp4": SourceVideoClock(Fraction(7, 3)),
              "second.mp4": SourceVideoClock(Fraction(1001, 30000))}
    output = str(tmp_path / "preview.mp4")
    command = capture_command(renderer, plan, output, monkeypatch, clocks,
                              scale_width=640, scale_height=360, fps=24)
    assert command[:-1] == SAVED_COMMANDS[case]
    assert Path(command[-1]).parent == tmp_path
    assert command[-1] != output
    assert Path(output).read_bytes() == b"rendered"


@pytest.mark.parametrize("problem,message", [
    ("empty", "EditPlan contains no clips"), ("dimensions", "dimensions must be positive"),
    ("fps", "fps must be positive"), ("music", "Music window must contain"),
    ("before", "starts before"), ("after", "ends after"), ("overlap", "Overlapping"),
    ("short", "shorter than one preview frame"),
])
def test_pure_builder_preserves_validation(problem, message):
    plan = plan_case("single")
    options = {}
    if problem == "empty":
        plan.clips = []
    elif problem == "dimensions":
        options["scale_width"] = 0
    elif problem == "fps":
        options["fps"] = 0
    elif problem == "music":
        plan.music_end = 2
    elif problem == "before":
        plan.clips = [clip(start=1.9)]
    elif problem == "after":
        plan.clips = [clip(start=2.1)]
    elif problem == "overlap":
        plan.clips = [clip(duration=.6), clip(start=2.5, duration=.4)]
    elif problem == "short":
        plan.clips = [clip(duration=.001)]
    builder = getattr(commands, "build_preview_command", None)
    assert callable(builder), "Command builder must expose timeline validation"
    clocks = {"video.mp4": SourceVideoClock(Fraction(0)),
              "second.mp4": SourceVideoClock(Fraction(0))}
    with pytest.raises(ValueError, match=message):
        builder(plan, "preview.mp4", clocks, **options)


def test_render_preserves_probe_seek_order_and_patch_points(tmp_path, monkeypatch):
    import clipflow.rendering.renderer as execution

    plan = plan_case("gaps")
    events = []
    timeline_parts = frame_timeline._timeline_video_parts

    def timeline(edit_plan, fps):
        events.append(("timeline", fps))
        return timeline_parts(edit_plan, fps)

    def probe(path):
        events.append(("probe", path))
        def seek(start):
            events.append(("seek", path, start))
            return f"{start:.9f}"
        return SimpleNamespace(start_timestamp=Fraction(0), seek_timestamp=seek)

    def run(command, **kwargs):
        events.append(("run", command[command.index("-frames:v") + 1], kwargs))
        Path(command[-1]).write_bytes(b"rendered")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(frame_timeline, "_timeline_video_parts", timeline)
    monkeypatch.setattr(execution.SourceVideoClock, "from_source", probe)
    monkeypatch.setattr(execution.subprocess, "run", run)
    execution.render_preview(plan, str(tmp_path / "preview.mp4"))
    assert events == [
        ("timeline", 30), ("probe", "second.mp4"), ("seek", "second.mp4", 1.25),
        ("probe", "video.mp4"), ("seek", "video.mp4", .1), ("seek", "video.mp4", 2),
        ("run", "120", {"stdin": renderer.subprocess.DEVNULL, "stdout": renderer.subprocess.PIPE,
                         "stderr": renderer.subprocess.PIPE, "text": True}),
    ]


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
            renderer.render_preview(plan, output)
    else:
        assert renderer.render_preview(plan, output) == str(Path(output).resolve())
        assert "FFmpeg completed with 1 diagnostic lines:  warning detail" in caplog.text
