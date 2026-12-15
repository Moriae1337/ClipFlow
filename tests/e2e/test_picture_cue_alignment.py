import json
import subprocess
import wave

import numpy as np
import pytest


def _video_pts(path):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(path),
    ]))
    return [float(frame["best_effort_timestamp_time"]) for frame in info["frames"]]


def _samples(path):
    data = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", "48000", "-ac", "1",
        "-f", "f32le", "-",
    ])
    return np.frombuffer(data, dtype="<f4")


def compare_renders(folder, noise):
    """Measure a synthetic color marker and the location of technical noise after AAC."""
    import anyio
    from scipy.signal import correlate, correlation_lags

    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.contracts.plan import EditPlan, TimelineClip
    from clipflow.interfaces.mcp.tools import create_server
    from clipflow.rendering.renderer import render_preview

    video = folder / "marker.mp4"
    graph = ("drawbox=c=blue:t=fill:enable='between(n,330,334)',"
             "drawbox=c=white:t=fill:enable='between(n,335,339)',"
             "drawbox=c=lime:t=fill:enable='between(n,340,367)',"
             "settb=1/1000,setpts='if(eq(N,335),11178,PTS)'")
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=160x90:r=30:d=18",
        "-vf", graph, "-fps_mode", "vfr", "-enc_time_base", "1:1000", "-an", str(video),
    ], check=True)
    source_pts = _video_pts(video)
    assert source_pts[335] == 11.178
    duration = 17.559

    async def inspect():
        jobs = EditJobs(Workspace(folder))
        try:
            server = create_server(jobs)
            args = dict(audio=noise.name, start=0, end=20, view="summary", window_seconds=duration)

            async def query(**extra):
                raw = await server.call_tool("music_cues", dict(args, **extra))
                blocks = raw[0] if isinstance(raw, tuple) else raw
                return json.loads(blocks[0].text)["windows"]

            before = await query()
            after = await query(picture=dict(peak=source_pts[335], preparation_start=source_pts[330],
                                             reaction_end=12.262, accents=[11.82, 5.02]))
            assert "picture" not in before
            candidate, early = after["picture"]["candidates"]
            assert candidate["reference_offsets_ms"][0] == 1798
            assert candidate["fits"] and not early["fits"]
            assert candidate["required_start"] == 0.642 and candidate["required_end"] == 18.201
            return before["options"][0]["start"], candidate["required_start"]
        finally:
            jobs.close()

    original = _samples(noise)
    measurements = []
    for number, start in enumerate(anyio.run(inspect)):
        clip = TimelineClip(asset_path=str(video), source_start=0, source_end=duration,
                            timeline_start=start, timeline_end=start + duration)
        plan = EditPlan(music_path=str(noise), music_start=start, music_end=start + duration, clips=[clip])
        output = folder / f"technical-{number}.mp4"
        render_preview(plan, str(output), scale_width=160, scale_height=90, fps=30)
        pts = _video_pts(output)
        raw = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(output), "-vf", "crop=2:2:80:44",
            "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
        ])
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 2, 2, 3)[:, 0, 0, :] > 180
        marks = np.flatnonzero(rgb.all(axis=1))
        assert len(pts) == len(rgb) == 527
        assert marks.tolist() == list(range(335, 340))
        assert rgb[330:335, 2].all() and rgb[340:368, 1].all()
        decoded = _samples(output)
        offset = correlation_lags(len(original), len(decoded))[correlate(original, decoded).argmax()] / 48000
        assert abs(offset - start) < 0.001
        video_time = pts[int(marks[0])]
        audio_time = 11.82 - offset
        measurements.append((start, video_time, float(audio_time), round((video_time - audio_time) * 1000, 3)))
    return measurements


def test_compare_fixed_picture_and_music_windows(tmp_path):
    pytest.importorskip("mcp")
    noise = tmp_path / "control.wav"
    rng = np.random.default_rng(21)
    pcm = np.zeros(20 * 48000, dtype="<i2")
    for a, b, level in [(5.02, 5.12, 3000), (11.82, 12.12, 6000)]:
        interval = pcm[round(a * 48000):round(b * 48000)]
        interval[:] = rng.choice([-level, level], len(interval))
    with wave.open(str(noise), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", ""))
        stream.writeframes(pcm.tobytes())
    before, after = compare_renders(tmp_path, noise)
    assert before[3] == pytest.approx(1786.667, abs=1)
    assert after[3] == pytest.approx(-11.333, abs=1)
