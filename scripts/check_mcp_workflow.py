"""Exercise the real MCP editing workflow using generated media and test decisions."""

import argparse
from array import array
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4
import wave


def create_media(root: Path):
    """Create unique moving video and pulsed music fixtures without remote media."""
    fixtures = root / f"fixtures-{uuid4().hex}"
    fixtures.mkdir(parents=True, exist_ok=False)
    video, music = fixtures / "source.mp4", fixtures / "music.wav"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i",
        "testsrc2=size=320x180:rate=24:duration=36", "-vf", "hue=h=60*floor(t/4)",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video),
    ], check=True, timeout=60)
    rate = 22050
    samples = array("h")
    for index in range(rate * 8):
        t = index / rate
        pulse = math.exp(-60 * (t % 0.5))
        value = 0.08 * math.sin(2 * math.pi * 220 * t) + 0.55 * pulse * math.sin(2 * math.pi * 900 * t)
        samples.append(round(value * 32767))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(music), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
    return video, music


def director_answer(request: dict, observations: dict) -> str:
    """Choose distinct eligible scenes for the synthetic test, without model inference."""
    storyboard = request["storyboard"]
    kind = request["response_schema"]["title"]
    if kind == 'SceneDescriptionBatch':
        ids = [card['scene_id'] for card in request['scene_cards']]
        return json.dumps(dict(descriptions=[dict(scene_id=i, subject='Colored geometric pattern',
            action='Pattern moves', final_visible_state='Colored geometric pattern',
            action_completion='uncertain', uncertainty='Synthetic test imagery') for i in ids]))
    if kind == 'SequenceOutline':
        return json.dumps(dict(status='ready', summary='Synthetic colored pattern progression', chapters=[dict(
            purpose='Show varied colored geometric patterns', duration_budget_seconds=4, needs=[dict(
                purpose='Continue colored pattern', visual_query='Colored geometric pattern moves',
                supporting_shot_ids=[shot['shot_id']]) for shot in storyboard['scenes'][:3]])]))
    if kind == 'SearchVerification':
        return json.dumps(dict(decisions=[
            dict(pair, verdict="confirmed", **observations[pair["scene_id"]]) for pair in storyboard["pairs"]
        ]))
    if kind == 'AssemblyDecision':
        return json.dumps(dict(status='ready', proposal_index=0, summary='Synthetic sequence', reasons=[dict(
            part_index=i, purpose='Continue pattern', transition_reason='Vary the pattern')
            for i in range(len(storyboard['parts']))]))
    raise RuntimeError('Unexpected catalog request: ' + kind)


async def check(root: Path, video: Path, music: Path):
    """Drive the production stdio server and verify real image, plan, and preview artifacts."""
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from PIL import Image

    repository = Path(__file__).resolve().parents[1]
    child_code = "\n".join([
        "import sys, urllib.request",
        "def forbidden(*args, **kwargs):",
        "    raise AssertionError('Inference API invoked')",
        "urllib.request.urlopen = forbidden",
        "from clipflow.interfaces.mcp_server import main",
        "sys.exit(main())",
    ])
    parameters = StdioServerParameters(command=sys.executable,
        args=["-c", child_code, "--workspace", str(root)], cwd=str(repository))
    image_count = 0
    request_count = 0

    def payload(result):
        if result.isError:
            raise RuntimeError(str(result.content))
        return json.loads(result.content[0].text)

    with anyio.fail_after(240):
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                started = payload(await session.call_tool("start_edit", {
                    "videos": [str(video)], "audio": str(music), "duration": 4,
                    "brief": "Verify synthetic colored action scenes", "model": "synthetic-test-client",
                }))
                job_id = started["job_id"]
                while True:
                    status = payload(await session.call_tool("get_edit_status", {"job_id": job_id, "wait_seconds": 2}))
                    if status["state"] in {"failed", "cancelled"}:
                        raise RuntimeError(status)
                    if status["state"] == "awaiting_model":
                        request = payload(await session.call_tool("get_model_request", {"job_id": job_id}))
                        request_count += 1
                        if request_count > 16:
                            raise RuntimeError("Synthetic answers unexpectedly require repeated repairs")
                        observations = {}
                        for card in request["scene_cards"]:
                            response = await session.call_tool("get_scene_card", {
                                "job_id": job_id, "request_id": request["request_id"], "scene_id": card["scene_id"],
                            })
                            if response.isError:
                                raise RuntimeError(response.content)
                            with Image.open(BytesIO(base64.b64decode(response.content[0].data))) as evidence:
                                assert evidence.width > 0 and evidence.height > 0
                                grid = evidence.convert("RGB").resize((4, 2))
                                observations[card["scene_id"]] = dict(
                                    seen=f"Upper color blocks at RGB {grid.getpixel((0, 0))} and {grid.getpixel((3, 0))}",
                                    reason=f"Lower pattern blocks at RGB {grid.getpixel((1, 1))} and {grid.getpixel((2, 1))}",
                                )
                            image_count += 1
                        payload(await session.call_tool("submit_model_response", {
                            "job_id": job_id, "request_id": request["request_id"], "response": director_answer(request, observations),
                        }))
                    if not status["active"]:
                        break
                for tool in ("render_edit", "inspect_edit"):
                    payload(await session.call_tool(tool, {"job_id": job_id}))
                    while True:
                        status = payload(await session.call_tool("get_edit_status", {"job_id": job_id, "wait_seconds": 2}))
                        if not status["active"]:
                            break
                    if status["operation_state"] != "completed":
                        raise RuntimeError(status)

                plan = json.loads(Path(status["outputs"]["plan"]).read_text(encoding="utf-8"))
                assert plan["clips"] and image_count
                assert plan["music_start"] >= 0 and plan["music_end"] > plan["music_start"]
                for clip in plan["clips"]:
                    assert 0 <= clip["source_start"] < clip["source_end"] <= 36.01
                    assert plan["music_start"] <= clip["timeline_start"] < clip["timeline_end"] <= plan["music_end"] + 0.001
                for name in ("plan", "preview", "review"):
                    assert Path(status["outputs"][name]).stat().st_size > 0
                return {"job_id": job_id, "requests": request_count, "images": image_count,
                        "clips": len(plan["clips"]), "outputs": status["outputs"]}


def main():
    """Run the generated-media workflow with a local MCP client and print its artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    root.mkdir(parents=True, exist_ok=True)
    video, music = create_media(root)
    import anyio
    print(json.dumps(anyio.run(check, root, video, music), indent=2))


if __name__ == "__main__":
    main()
