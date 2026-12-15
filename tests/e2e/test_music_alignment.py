"""Exercise a twenty-second edit with a noise cue and a silent color-marker render."""

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest


def test_music_cue_to_decoded_action_and_cut_times(tmp_path, monkeypatch):
    """Follow the selected song sample through MCP timing and decode the resulting frames."""
    pytest.importorskip("mcp")
    import anyio

    from clipflow.application.editing import agent_cut, timing
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace
    from clipflow.catalog import SourceCatalog, fingerprint_source
    from clipflow.contracts.plan import EditPlan
    from clipflow.interfaces.mcp.tools import create_server
    from clipflow.rendering.renderer import render_preview

    video, audio, mute = tmp_path / "colors.mp4", tmp_path / "noise.wav", tmp_path / "silent.wav"
    rate = 48000
    samples = np.zeros(30 * rate, dtype="<i2")
    for path in (mute, audio):
        if path == audio:
            start = round(15.237 * rate)
            samples[start:start + 3840] = np.random.default_rng(13).choice([-9000, 9000], 3840)
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(samples.tobytes())
    filters = [f"drawbox=c={color}:t=fill:enable='gte(n,{300 * i})'"
               for i, color in enumerate(["red", "blue", "lime", "yellow", "magenta"])]
    filters.append("drawbox=c=white:t=fill:enable='between(n,675,679)'")
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=s=160x90:r=30:d=45",
        "-vf", ",".join(filters), "-an", str(video),
    ], check=True)

    # The catalog, visual review and dialogue are outside this timing experiment.
    shots = [dict(shot_id=f"{i:02d}" * 32, candidate=dict(
        source_start=i * 10.0, source_end=i * 10.0 + 5, asset_id="v", file_path=str(video),
    )) for i in range(5)]
    snapshot = dict(source_id=fingerprint_source(video), analysis_id="fixture", source_path=str(video), shots=shots)
    monkeypatch.setattr(SourceCatalog, "get_source_analysis", lambda *_: snapshot)
    monkeypatch.setattr(SourceCatalog, "descriptions_for", lambda *_: [])
    monkeypatch.setattr(timing, "cached_safe_spans", lambda *args, **kwargs: {
        str(i): [(i * 10, i * 10 + 5)] for i in range(5)
    })
    for key in ("source_speech", "muted_spans", "cut_sheets", "picked_sheets"):
        monkeypatch.setattr(agent_cut, key, lambda *_: [])
    monkeypatch.setattr(agent_cut, "load_transcript", lambda *_: None)
    monkeypatch.setattr(agent_cut, "clear_edges", lambda clip, *_: (clip, None))
    moments = [dict(shot=s["shot_id"], saw="wide: color", role="color") for s in shots]
    chapter = dict(needs=list("abcde"), source=[0, 45], moments=moments, story="colors")
    jobs = EditJobs(Workspace(tmp_path))
    monkeypatch.setattr(jobs, "_planned_chapter", lambda *_: chapter)
    monkeypatch.setattr(jobs, "_looked", lambda *_: None)

    async def run():
        server = create_server(jobs)

        async def call(name, **args):
            reply = await server.call_tool(name, dict(audio=audio.name, **args))
            blocks = reply[0] if isinstance(reply, tuple) else reply
            return json.loads(blocks[0].text)

        evidence = await call("music_cues", start=5, end=25, view="summary", pulse_tolerance_ms=40)
        target = evidence["attacks"][0]["at"]
        assert target == 15.237
        moments[2]["hit"] = target
        return await call("try_cut", video=video.name, music_start=5, duration=20, cut_times=[9, 13, 17, 21],
                          events=[dict(clip=2, source_event=22.5, target_beat=target, action_span=[22.3, 22.7])])

    try:
        result = anyio.run(run)
    finally:
        jobs.close()
    assert result["plan"], result["problems"]
    assert [row["preview_frame"] for row in result["cut_report"]] == [120, 240, 360, 480]
    assert result["clips"][2]["event"]["preview_frame"] == 307
    plan = EditPlan.model_validate_json(Path(result["plan"]).read_text(encoding="utf-8"))
    output = tmp_path / "silent.mp4"
    render_preview(plan.model_copy(update=dict(music_path=str(mute))), str(output),
                   scale_width=160, scale_height=90, fps=30)
    pixels = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-i", str(output), "-vf", "crop=2:2:80:44",
        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, 2, 2, 3)[:, 0, 0, :]
    assert len(rgb) == 600
    colors = rgb > 180
    assert np.flatnonzero(colors.all(axis=1)).tolist() == list(range(307, 312))
    colors[307:312] = colors[306]
    assert (np.flatnonzero(np.any(colors[1:] != colors[:-1], axis=1)) + 1).tolist() == [120, 240, 360, 480]
    pts = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(output),
    ]))["frames"]
    assert float(pts[307]["best_effort_timestamp_time"]) == pytest.approx(10.233333, abs=1e-6)
