"""Exercise audio review on generated nonmusical signals."""

import base64
import io
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from clipflow.core.workspace import Workspace
from clipflow.sound.mix import mix_measure
from clipflow.sound.mix.mix_measure import compare_windows, levels, quiet_intervals
from clipflow.sound.sound_review import inspect_audio, listen_audio

RATE = 48000


@pytest.fixture
def source(tmp_path):
    pcm = np.zeros((RATE, 2))
    pcm[12000] = .7
    pcm[24000:28800] = np.random.default_rng(1506).uniform(-.1, .1, (4800, 2))
    sf.write(tmp_path / "sample.wav", pcm, RATE, subtype="FLOAT")
    return Workspace(tmp_path)


def _video(ws, delay):
    name = f"fixture-{delay}.mp4"
    inputs = [] if delay is None else [
        "-itsoffset", str(delay), "-i", str(ws.root / "sample.wav"), "-c:a", "aac",
    ]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=160x90:r=25:d=1",
         *inputs, "-c:v", "libx264", str(ws.root / name)], check=True, timeout=30,
    )
    return name


def test_mcp_review(source):
    pytest.importorskip("mcp")
    import anyio
    from mcp.shared.memory import create_connected_server_and_client_session

    from tests.helpers.operations_server import create_server

    video = _video(source, 0)

    async def run():
        server = create_server(SimpleNamespace(workspace=source))
        async with create_connected_server_and_client_session(server) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            before = set(source.root.rglob("*"))
            for name in ("listen_audio", "inspect_audio"):
                assert tools[name].annotations.readOnlyHint
            for path in ("sample.wav", video):
                response = await client.call_tool("listen_audio", dict(path=path, start=0, end=2))
                block, = response.content
                assert block.type == "audio" and block.mimeType == "audio/wav"
                data, rate = sf.read(io.BytesIO(base64.b64decode(block.data)))
                assert data.shape == (RATE, 2) and rate == RATE
                assert np.argmax(abs(data[:, 0])) == 12000
            result = await client.call_tool("inspect_audio", dict(
                path=video, start=0, end=1, reference="sample.wav",
                marks=[dict(preview_start=.1, preview_end=.15), dict(preview_start=.5, preview_end=.6)],
            ))
            assert not result.isError
            report = result.structuredContent or json.loads(result.content[0].text)
            assert report["target"]["stream"]["codec"] == "aac"
            assert report["target"]["full_file"]["peak_dbtp"] < 0
            assert report["target"]["window"]["peak_s"] == .25
            assert report["comparison"]["delta_ms"] == 0
            assert report["marks"][0]["target"]["flags"] == ["quiet"]
            assert report["marks"][1]["target"]["flags"] == []
            assert report["listening"] == "not_verified"
            assert set(source.root.rglob("*")) == before

    anyio.run(run)


def test_loss_and_missing_coverage(source):
    pcm = np.zeros((27000, 2))
    sf.write(source.root / "empty.wav", pcm, RATE)
    result = inspect_audio(source, "empty.wav", 0, 1, "sample.wav", [
        dict(preview_start=.5, preview_end=.6), dict(preview_start=.22, preview_end=.28),
    ])
    assert result["target"]["window"]["peak_s"] is None
    assert "peak_dbtp" in result["target"]["unavailable"]
    assert result["comparison"]["delta_ms"] is None
    assert "incomplete" in result["marks"][0]["target"]["flags"]
    assert "possible_loss" in result["marks"][1]["target"]["flags"]
    tail = inspect_audio(source, "empty.wav", .57, .6, "sample.wav", [
        dict(preview_start=.57, preview_end=.6),
    ])
    assert tail["target"]["actual_end_s"] is None
    assert tail["target"]["window"]["uncertainty"] == ["missing"]
    assert tail["marks"][0]["target"]["flags"] == ["incomplete", "possible_loss"]


def test_timing_and_quiet():
    x = np.zeros((RATE, 2))
    x[12000, 1] = 1
    assert quiet_intervals(x, 0, -70) == [[0, .25], [.26, 1]]
    assert compare_windows(np.roll(x, 3840, axis=0), x)["delta_ms"] == 80
    assert compare_windows(x, np.roll(x, 3840, axis=0))["delta_ms"] == -80
    assert compare_windows(x, x * 0)["delta_ms"] is None
    x[::480, 1] = 1
    assert levels(x, 0)["peak_s"] is None
    assert compare_windows(x, x)["uncertainty"] == ["ambiguous_match"]


def test_invalid_review(source):
    with pytest.raises(ValueError, match="Missing audio"):
        listen_audio(source, _video(source, None), 0, 1)
    for start, end in [(0, 5.1), (-1, 1), (1, 1), (1, 2), (0, float("inf"))]:
        with pytest.raises(ValueError):
            listen_audio(source, "sample.wav", start, end)
    with pytest.raises(ValueError):
        inspect_audio(source, "sample.wav", 0, 1, marks=[dict(preview_start=None, preview_end=1)])
    with pytest.raises((ValueError, FileNotFoundError)):
        listen_audio(source, "../sample.wav", 0, 1)


@pytest.mark.parametrize("name, extra", [("late.mov", ["-itsoffset", "0.31"])])
def test_a_late_excerpt_seeks_and_returns_the_same_samples(tmp_path, monkeypatch, name, extra):
    noise = np.random.default_rng(4).uniform(-.4, .4, (80 * 44100, 2))
    sf.write(tmp_path / "source.wav", noise, 44100)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=32x32:r=5:d=80", *extra,
                    "-i", str(tmp_path / "source.wav"), "-map", "1:a", *(["-map", "0:v"] if extra else []),
                    "-c:a", "pcm_s16le", str(tmp_path / name)], check=True, timeout=30)
    commands = []
    run = mix_measure.processes.check_output
    monkeypatch.setattr(mix_measure.processes, "check_output", lambda args, **kw: commands.append(args) or run(args, **kw))
    window = round(71.234 * RATE), round(73.1 * RATE)
    fast, timing = mix_measure.decode_window(tmp_path / name, *window)
    assert "-ss" in commands[-1]
    monkeypatch.setattr(mix_measure, "_SEEK_FROM_SECONDS", 1000)
    slow, expected = mix_measure.decode_window(tmp_path / name, *window)
    assert "-ss" not in commands[-1] and timing == expected
    np.testing.assert_array_equal(fast, slow)
