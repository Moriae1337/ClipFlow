"""Compare direct Python blur with stacks saved by compose_layers.adjust.

Run python -m benchmarks.blur_paths with FFmpeg on PATH. Compare float pixels
before encoding. Guide lengths measure optional discovery, not agent cost.
"""

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from clipflow.agent.jobs import EditJobs
from clipflow.agent.mcp.server import create_server
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.raster.blurs import directional_blur
from clipflow.picture.rendering.raster.draw_temporal import pixel_motion_blur
from clipflow.picture.rendering.raster.stack_cpu import render_stack


async def compare(root: Path) -> None:
    """Use the same moving pattern for both paths and check for inactive effects."""
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
        "-frames:v", "12", str(root / "source.mp4"),
    ], check=True)
    server = create_server(EditJobs(Workspace(root)))
    for guides in [["@effects"], ["compose_layers.adjust.MotionBlur"]]:
        reply = await server.call_tool("project_context", {"guides": guides})
        print(guides, len(reply[0].text), "characters")

    image = np.zeros((180, 320, 4), np.float32)
    image[..., 3] = 1
    image[50:120, 80:140, :3] = np.random.default_rng(7).random((70, 60, 3))
    transform = {"kind": "transform", "offset_x": {"keys": [{"at": 0, "value": 0}, {"at": 1, "value": .3}]}}
    sharp = EffectStack(effects=[transform])
    for name, spec in [
        ("directional", {"effects": [{"kind": "directional_blur", "length": .06, "angle_deg": 25}]}),
        ("motion", {"effects": [transform], "motion_blur": {"samples": 8, "shutter_degrees": 180}}),
    ]:
        direct = EffectStack.model_validate(spec) if name == "motion" else None
        options = dict(video="source.mp4", layer_id=name, start_frame=0, duration_frames=12, effects=spec)
        reply = await server.call_tool("compose_layers", {"action": "adjust", "options": options})
        path = root / json.loads(reply[0].text)["composition"]
        saved = EffectStack.model_validate(json.loads(path.read_text("utf8"))["layers"][-1]["effects"])
        for frame in range(12):
            source = np.roll(image, frame * 3, axis=1)
            if direct is None:
                expected = directional_blur(source, .06, 25)
                baseline = source
            else:
                expected = render_stack(source, direct, frame, frame_count=12)
                baseline = render_stack(source, sharp, frame, frame_count=12)
            actual = render_stack(source, saved, frame, frame_count=12)
            np.testing.assert_array_equal(actual, expected)
            assert not np.array_equal(actual, baseline)
        print(name, "12 matching frames, all changed")

    current = np.roll(image, 4, axis=1)
    blurred = pixel_motion_blur(current, image, .5, .1, .3, 8)
    assert not np.array_equal(current, blurred)
    np.testing.assert_array_equal(current, pixel_motion_blur(current, current, .5, .1, .3, 8))
    print("Optical flow changed moving pixels and preserved the static frame")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(compare(Path(folder)))
