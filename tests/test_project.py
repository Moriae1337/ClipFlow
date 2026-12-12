"""Matched project renders with deterministic picture and audio clocks."""

import shutil
import subprocess
from statistics import median
from time import perf_counter

import numpy as np
import pytest

from clipflow.application.editing.project import render_project
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.project import Adjustment, ProjectPlan
from clipflow.contracts.review_policy import ReviewPolicy


def _luma(path):
    import av

    with av.open(str(path)) as media:
        return np.array([f.to_ndarray(format="gray").mean() for f in media.decode(video=0)])


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Needs FFmpeg")
def test_project(tmp_path):
    pytest.importorskip("av")
    ws = Workspace(tmp_path)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "nullsrc=s=160x90:r=24:d=2,geq=lum='if(lt(N,24),30+7*N,16)':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=2",
            "-crf",
            "0",
            str(tmp_path / "test.mp4"),
        ],
        check=True,
    )
    plan = ProjectPlan(
        width=160,
        height=90,
        edit=dict(
            music_path="test.mp4",
            music_start=0.25,
            music_end=1.25,
            clips=[
                dict(
                    asset_path="test.mp4",
                    source_start=t,
                    source_end=t + 0.5,
                    timeline_start=0.25 + i / 2,
                    timeline_end=0.75 + i / 2,
                )
                for i, t in enumerate([0.125, 1])
            ],
        ),
    )
    assert render_project(ws, plan)["total"] == 24
    assert not (tmp_path / "output").exists()

    def run(**kwargs):
        result = render_project(ws, plan, True, **kwargs)
        assert result["qa"]["clock_ok"], result["qa"]
        return result, _luma(tmp_path / result["output"])

    result, reference = run()
    print(result["qa"])
    assert "qa_policy" not in result
    policy = ReviewPolicy(still_seconds=0.75)
    revised, pixels = run(qa_policy=policy)
    assert revised["qa_policy"] == policy.model_dump()
    assert revised["qa"]["intervals"] == [dict(kind="black", start=12, end=24)]
    assert all(block["cached"] for block in revised["blocks"])
    np.testing.assert_array_equal(reference, pixels)
    with pytest.raises(ValueError):
        ReviewPolicy(still_seconds=-1)
    with pytest.raises(ValueError):
        ReviewPolicy.model_validate({"still_second": 1})

    assert ProjectPlan.model_validate_json((tmp_path / result["plan"]).read_bytes()) == plan
    assert render_project(ws, result["plan"]) == render_project(ws, plan)
    with pytest.raises(ValueError, match="inside"):
        render_project(ws, "../escaped.json")
    future = plan.model_dump(mode="json")
    future["edit"]["clips"][0]["unknown_stack"] = []
    with pytest.raises(ValueError, match="Unsupported TimelineClip"):
        ProjectPlan.model_validate(future)
    assert result["qa"]["anchors"][0]["source_pts"] == pytest.approx(0.125)
    assert result["qa"]["anchors"][1]["status"] == "ambiguous"
    assert {x["kind"]: x["start"] for x in result["qa"]["intervals"]} == {"black": 12, "still": 12}
    times = {True: [], False: []}
    for _ in range(3):
        for reuse in (False, True):
            begin = perf_counter()
            data, frames = run(reuse=reuse)
            times[reuse].append(perf_counter() - begin)
            assert all(b["cached"] == reuse for b in data["blocks"])
            np.testing.assert_array_equal(frames, reference)
    print(times, {k: median(v) for k, v in times.items()})
    _, excerpt = run(start=8, end=17)
    print("range max", max(abs(excerpt - reference[8:17])))
    np.testing.assert_allclose(excerpt, reference[8:17], atol=5)
    plan.animation = [dict(id="pulse", kind="invert", start=6, end=7)]
    targets = render_project(ws, plan)["animation_targets"]
    print("support", {k: v["supported"] for k, v in targets.items()})
    assert targets["preview"]["supported"]
    animated, pixels = run()
    print("invert", pixels - reference)
    assert abs(pixels[6] - reference[6]) > 50
    assert np.flatnonzero(abs(pixels - reference) > 5).tolist() == [6]
    from clipflow.application.mcp.animation import load_animation

    assert load_animation(ws, animated["animation"]["path"]).effects[0].start == 6
    plan.animation = []
    plan.adjustments = [Adjustment(start=6, end=10, brightness=0.15)]
    _, graded = run()
    print("grade delta", graded - reference)
    assert np.flatnonzero(abs(graded - reference) > 5).tolist() == [6, 7, 8, 9]
    plan.edit.clips[0].source_start += 0.125
    plan.edit.clips[0].source_end += 0.125
    changed, _ = run()
    assert [b["cached"] for b in changed["blocks"]] == [False, True]
    short, _ = run(start=13, end=18)
    assert len(short["blocks"]) == 1
    with pytest.raises(ValueError):
        render_project(ws, plan, True, 10, 5)
