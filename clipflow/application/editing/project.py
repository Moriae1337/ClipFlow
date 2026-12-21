"""Validate and render an editable project with independent picture and sound."""

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional, Union
from uuid import uuid4

from clipflow.application.editing.audio_handoff import save_edit_audio
from clipflow.application.editing.audio_revision import read_audio_version
from clipflow.application.editing.audio_timeline import _media, mix_audio
from clipflow.application.mcp.typography import _font, typography
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.audio_timeline import AudioLock
from clipflow.contracts.composition import Composition
from clipflow.contracts.layer import VisualLayer
from clipflow.contracts.project import ProjectPlan
from clipflow.contracts.review_policy import ReviewPolicy
from clipflow.infrastructure.json_io import digest_json, write_json_atomic
from clipflow.infrastructure.source_identity import source_signature
from clipflow.rendering.commands import _build_audio_filtergraph
from clipflow.rendering.mapped_renderer import _validate_dialogue
from clipflow.rendering.project_join import project_inputs, tagged_bt709
from clipflow.rendering.project_qa import inspect_output
from clipflow.rendering.project_trace import trace_block
from clipflow.rendering.renderer import render_preview
from clipflow.rendering.shared_fonts import ass_fonts
from clipflow.rendering.timeline import _timeline_video_parts


def _run(folder, args):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-n", *args], cwd=folder, capture_output=True, timeout=1800
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-1500:])


def _audio_warnings(p, total):
    """Flag possible omissions and predictable boundary crossings without decoding."""
    active = [track for track in p.audio.tracks if not track.muted]
    if not active:
        yield "All audio tracks are muted."
    roles = {track.role for track in active}
    if "music" not in roles:
        yield "Legacy music is replaced and no music track is active. Check any flattened mix."
    if p.edit.dialogue_overlays and "voice" not in roles:
        yield "Legacy dialogue is replaced and no voice track is active. Check any flattened mix."
    if p.audio.duration > total / p.fps:
        yield "Audio extends beyond the last picture frame and will be trimmed."
    for track in active:
        for index, event in enumerate(track.events):
            if event.anchor != "start" or not isinstance(event.tempo, (int, float)):
                continue
            end = event.at + event.duration / event.rate / event.tempo
            if event.at < 0 or end > p.audio.duration + 1 / 48000:
                yield f"Event {index} on {track.name} may be trimmed. Check the mix report."


def _prepare(ws, p, total):
    edit = p.edit.model_copy(deep=True)
    for clip in edit.clips:
        clip.asset_path = str(ws.video(clip.asset_path))
    if p.audio:
        if abs(p.audio.duration - total / p.fps) > 1 / p.fps:
            raise ValueError("Match the audio timeline to picture within one frame.")
        for track in p.audio.tracks:
            for event in track.events:
                _media(ws, event.path, sfx=track.role == "sfx")
                if event.stem:
                    _media(ws, event.stem)
    else:
        edit.music_path = str(_media(ws, edit.music_path))
        for line in edit.dialogue_overlays:
            line.asset_path = str(_media(ws, line.asset_path))
        _validate_dialogue(edit)
    if getattr(edit, "transitions", ()) and edit.transition_fps != p.fps:
        raise ValueError("Transition fps mismatch.")
    if p.typography:
        for title in p.typography.titles:
            _font(ws, title.font)
            if title.end > total:
                raise ValueError("Title exceeds project.")
    if any(m.frame >= total for m in p.markers) or any(
        not a.start < (a.end or total) <= total for a in p.adjustments
    ):
        raise ValueError("Marker or grade outside project.")
    files = {}
    for name, value, suffix in [("grade.cube", p.lut, ".cube"), ("text.ass", p.subtitles, ".ass")]:
        if value:
            path = ws.overlay(value) if suffix == ".ass" else ws.contained(ws.root / value)
            if path.suffix.lower() != suffix or not path.is_file():
                raise ValueError(f"Expected local {suffix} file.")
            files[name] = path
    return edit, files


def _piece(ws, folder, p, edit, index, length, linked, reuse):
    cut = edit.model_copy(deep=True)
    cut.dialogue_overlays = []
    cut.music_path = "silence.wav"
    if not linked:
        cut.music_start, cut.music_end = 0, length / p.fps
        cut.clips = [] if index is None else [cut.clips[index]]
        for clip in cut.clips:
            clip.timeline_start, clip.timeline_end = 0, cut.music_end
    sources = {c.asset_path: source_signature(Path(c.asset_path)) for c in cut.clips}
    ordinary = bool(
        not linked
        and cut.clips
        and cut.clips[0].speed == 1
        and cut.clips[0].time_map is None
        and not getattr(cut.clips[0], "effect_stack", None)
    )
    key = digest_json([1, cut.model_dump(mode="json"), sources, p.width, p.height, p.fps])
    cache = ws.cache_path("picture", key + ".json")
    if reuse and cache.is_file():
        try:
            saved = json.loads(cache.read_bytes())
            picture = ws.video(saved["path"], allow_generated=True)
            if saved["key"] == key and source_signature(picture) == saved["signature"]:
                if not ordinary or saved.get("trace"):
                    return picture, True, saved.get("trace")
        except (OSError, KeyError, ValueError, TypeError):
            pass
    picture = folder / (uuid4().hex + ".mp4")
    trace = None
    if cut.clips:
        cut.music_path = str(folder / "silence.wav")
        if ordinary:
            trace = trace_block(cut, picture, p.width, p.height, p.fps)
        else:
            render_preview(cut, str(picture), p.width, p.height, p.fps)
    else:
        _run(
            folder,
            [
                "-f",
                "lavfi",
                "-i",
                f"color=black:s={p.width}x{p.height}:r={p.fps}",
                "-frames:v",
                str(length),
                "-c:v",
                "libx264",
                str(picture),
            ],
        )
    if reuse:
        cache.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            cache,
            dict(
                key=key,
                path=picture.relative_to(ws.root).as_posix(),
                signature=source_signature(picture),
                trace=trace,
            ),
            overwrite=True,
        )
    return picture, False, trace


def _finish(ws, folder, p, edit, files, pieces, origin, start, end, total, binding=None):
    fps = p.fps
    for name, path in files.items():
        shutil.copyfile(path, folder / name)
    args, labels = [], []
    for i, path in enumerate(pieces):
        args += ["-i", str(path)]
        labels.append(f"[{i}:v]")
    graph = ["".join(labels) + f"concat=n={len(labels)}:v=1:a=0,settb=1/{fps},setpts=N+{origin}"]
    if p.lut:
        graph.append("lut3d=grade.cube")
    for a in p.adjustments:
        graph.append(
            f"eq=contrast={a.contrast}:brightness={a.brightness}:saturation={a.saturation}:"
            f"gamma={a.gamma}:enable='between(t,{a.start / fps - 0.000001},{(a.end or total) / fps - 0.000001})'"
        )
    if binding:
        # Grade on the absolute project clock, then pipe only the requested frames.
        graph.append(f"trim=start_frame={start - origin}:end_frame={end - origin},setpts=PTS-STARTPTS")
        picture_inputs, graded = args, graph
        args, labels = [], ["[0:v]"]
        graph = [f"[0:v]settb=1/{fps},setpts=N+{start}",
                 "scale=flags=area:out_color_matrix=bt709:out_range=tv", "format=yuv420p"]
        origin = start
    if p.subtitles:
        graph.append("ass=text.ass" + ass_fonts())
    mix = None
    if p.audio:
        mix = mix_audio(ws, p.audio)
        if p.audio_lock and mix["audio_lock"]["master_sha256"] != p.audio_lock.master_sha256:
            raise ValueError("Rendered WAV differs from the checked master. Review sources and mix again.")
        master = ws.audio(mix["master"])
    else:
        master = folder / "legacy.wav"
        inputs = ["-i", edit.music_path]
        for line in edit.dialogue_overlays:
            inputs += ["-i", line.asset_path]
        _run(
            folder,
            inputs
            + [
                "-filter_complex",
                "".join(_build_audio_filtergraph(edit, 0, 1)),
                "-map",
                "[outa]",
                "-c:a",
                "pcm_f32le",
                str(master),
            ],
        )
    args += ["-i", str(master)]
    titles = None
    if p.typography:
        clock = folder / "clock.mp4"
        _run(
            folder,
            [
                "-f",
                "lavfi",
                "-i",
                f"color=black:s={p.width}x{p.height}:r={fps}",
                "-frames:v",
                str(total),
                "-preset",
                "ultrafast",
                str(clock),
            ],
        )
        titles = typography(ws, clock.relative_to(ws.root).as_posix(), p.typography, True)
        args += ["-i", str(ws.video(titles["output"], allow_generated=True))]
        graph[-1] += f"[base];[base][{len(labels) + 1}:v]overlay=shortest=1"
    # Raw YUV pipes lose tags. Restore them on frames before encoder negotiation.
    if binding or (not p.lut and tagged_bt709(clip.asset_path for clip in edit.clips)):
        graph.append("setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
    graph.append(f"trim=start_frame={start - origin}:end_frame={end - origin},setpts=PTS-STARTPTS[v]")
    audio = f"[{len(labels)}:a]apad,atrim=start={start / fps}:end={end / fps},asetpts=PTS-STARTPTS[a]"
    output = args + [
        "-filter_complex", ",".join(graph) + ";" + audio,
        "-map", "[v]", "-map", "[a]", "-r", str(fps), "-pix_fmt", "yuv420p",
        "-c:v", "libx264", "-crf", str(p.crf), "-c:a", "aac", "-b:a", "320k",
        "-movflags", "+faststart",
    ]
    warnings = []
    if binding:
        from clipflow.rendering.project_layers import render_project_layers

        output += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        warnings = render_project_layers(folder, binding, start, end, picture_inputs, graded, output)
    else:
        _run(folder, [*output, "preview.mp4"])
    return mix, titles, warnings


def _animate(ws, folder, pieces, animation):
    """Keep a clean silent base for native animation interchange."""
    from clipflow.application.mcp.animation import snapshot
    from clipflow.rendering.animation_video import render_video

    base = folder / "picture.mp4"
    output = folder / "animation.mp4"
    args = []
    for path in pieces:
        args.extend(["-i", str(path)])
    graph = "".join(f"[{i}:v]" for i in range(len(pieces)))
    fps = animation.rate.numerator
    graph += f"concat=n={len(pieces)}:v=1:a=0,settb=1/{fps},setpts=N[v]"
    _run(
        folder,
        args
        + [
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-an",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-crf",
            "0",
            str(base),
        ],
    )
    bound = animation.model_copy(update={"video": base.relative_to(ws.root).as_posix()})
    details = snapshot(folder, bound)
    render_video(base, output, bound, include_audio=False)
    return output, details


def render_project(
    ws: Workspace, plan: Union[ProjectPlan, str], render=False, start=0, end=None, reuse=True,
    qa_policy: Optional[ReviewPolicy] = None,
    audio_lock: Optional[AudioLock] = None,
):
    """Validate first. Explicit rendering publishes a snapshot and a frame-range preview."""
    return _process_project(ws, plan, render, start, end, reuse, qa_policy, audio_lock=audio_lock)


def replace_project_source(
    ws: Workspace,
    plan: Union[ProjectPlan, str],
    layer_id: str,
    source: str,
    allow_alpha_loss: bool = False,
) -> dict:
    """Save a validated project revision without rendering media."""
    return _process_project(ws, plan, replacement=(layer_id, source, allow_alpha_loss))


def load_project_plan(ws: Workspace, name: str, *, allow_edit_snapshot: bool = False) -> ProjectPlan:
    """Load a project document, optionally accepting a timed edit snapshot for inspection."""
    source = ws.contained(ws.root / name)
    if source.suffix.lower() != ".json" or not source.is_file() or source.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Expected a workspace project JSON up to 16 MiB.")
    raw = source.read_bytes()
    if allow_edit_snapshot:
        data = json.loads(raw)
        if isinstance(data, dict) and "edit" not in data and data.get("transition_fps"):
            return ProjectPlan.model_validate(dict(edit=data, fps=data["transition_fps"]))
    return ProjectPlan.model_validate_json(raw)


def _process_project(
    ws: Workspace,
    plan: Union[ProjectPlan, str],
    render=False,
    start=0,
    end=None,
    reuse=True,
    qa_policy: Optional[ReviewPolicy] = None,
    *,
    replacement: tuple[str, str, bool] | None = None,
    audio_lock: Optional[AudioLock] = None,
):
    """Share project validation across inspection, revision and rendering."""
    p = load_project_plan(ws, plan) if isinstance(plan, str) else plan
    if audio_lock and p.audio_lock and audio_lock != p.audio_lock:
        raise ValueError("Project already pins a different audio version.")
    lock = audio_lock or p.audio_lock
    if lock:
        _, checked = read_audio_version(ws, lock.path, lock.version)
        if p.audio is not None and p.audio != checked:
            raise ValueError("Project audio differs from the checked plan.")
        p = p.model_copy(update={"audio": checked, "audio_lock": lock})
    parts, total = _timeline_video_parts(p.edit, p.fps)
    end = total if end is None else end
    if not p.edit.clips or not 0 <= start < end <= total:
        raise ValueError("Expected clips and a nonempty frame range within the edit.")
    edit, files = _prepare(ws, p, total)
    linked = bool(getattr(edit, "transitions", ()))
    report = dict(
        start=start,
        end=end,
        total=total,
        linked_picture=linked,
        sound="AudioTimeline replaces legacy music and overlays" if p.audio else "legacy",
        compatibility=[
            "H.264 preview includes lossy preview intermediates and flattened layers.",
            "Native interchange covers animation on the silent base only. Keep project JSON for edits and finishing.",
            "Full mix and title clocks retained even for ranges. Check speech across retimes manually.",
            "Markers are metadata. Source PTS matches are estimates, not lip-sync measurements.",
        ],
    )
    if p.audio:
        report["audio_tracks"] = [
            dict(name=t.name, role=t.role, muted=t.muted, events=len(t.events))
            for t in p.audio.tracks
        ]
        report["replaced_audio"] = dict(music=p.edit.music_path,
                                        dialogue_events=len(p.edit.dialogue_overlays))
        report["compatibility"].extend(_audio_warnings(p, total))
    if lock:
        report["audio_lock"] = lock.model_dump(mode="json")
    if qa_policy is not None:
        report["qa_policy"] = qa_policy.model_dump(mode="json")
    if p.animation:
        from clipflow.animation.interchange import TARGETS, preflight
        from clipflow.animation.model import Animation, Rate

        animation = Animation(
            video="picture.mp4", frames=total, rate=Rate(numerator=p.fps), effects=tuple(p.animation)
        )
        report["animation_targets"] = {k: preflight(animation, k) for k in TARGETS}
        report["compatibility"].append("Animation renders the full picture clock even for a range.")
        if render and not report["animation_targets"]["preview"]["supported"]:
            raise ValueError("Unsupported animation. Inspect preflight before rendering.")
    binding = None
    if replacement is not None and not p.layers:
        raise ValueError("Project has no visual layers")
    if p.layers:
        from clipflow.application.mcp.overlay_layers import (
            check_alpha_replacement,
            prepare_project_layers,
            prepare_source_replacement,
        )

        # A timeline mask must not follow different cuts or changed source media.
        sources = {path: source_signature(Path(path)) for path in {c.asset_path for c in edit.clips}}
        identity = digest_json([p.edit.model_dump(mode="json"), p.animation, sources, p.width, p.height, p.fps])
        base = VisualLayer(id="base", source_id="@edit:" + identity, duration_frames=total)
        scene = Composition(
            id="project", width=p.width, height=p.height,
            fps_num=p.fps, duration_frames=total, layers=(base, *p.layers),
        )
        if replacement is not None:
            layer_id, source, allow_alpha_loss = replacement
            previous = scene
            scene = prepare_source_replacement(ws, scene, layer_id, source)
        binding = prepare_project_layers(ws, scene)
        scene = binding[0]
        if replacement is not None:
            check_alpha_replacement(ws, previous, scene, layer_id, allow_alpha_loss)
        p = p.model_copy(update={"layers": scene.layers[1:]})
        report["layers"] = {
            "order": [layer.id for layer in scene.layers],
            "validation": "sources_and_masks",
            "render_supported": True,
            "mask_source_id": base.source_id,
        }
        report["compatibility"].append(
            "Project layers use 8-bit SDR BT.709 after grading, before subtitles and typography. "
            "Untagged inputs are interpreted as BT.709. Layer audio is ignored. No native project layer export."
        )
    if replacement is not None:
        payload = p.model_dump(mode="json")
        encoded = json.dumps(payload, indent=2, allow_nan=False).replace("\n", os.linesep).encode("utf-8")
        if len(encoded) > 16 * 1024 * 1024:
            raise ValueError("Project JSON exceeds 16 MiB")

        folder = ws.create_run("project-" + uuid4().hex)
        path = folder / "project.json"
        write_json_atomic(path, payload, overwrite=False)
        return {
            **report,
            "plan": path.relative_to(ws.root).as_posix(),
            "revision": digest_json(payload),
            "layer_id": replacement[0],
        }
    if not render:
        return report
    folder = ws.create_run("project-" + uuid4().hex)
    write_json_atomic(folder / "project.json", p.model_dump(mode="json"), overwrite=False)
    with wave.open(str(folder / "silence.wav"), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", ""))
        for _ in range(total // p.fps + 1):
            wav.writeframes(bytes(16000))
    cursor, anchors, blocks = 0, {}, []
    for part in parts:
        index = part.input_index
        if index is not None:
            clip = edit.clips[index]
            if (
                clip.time_map is None
                and clip.speed == 1
                and not getattr(clip, "effect_stack", None)
                and not linked
            ):
                anchors[cursor] = (index, clip)
        if (cursor < end and cursor + part.frame_count > start) or p.typography or p.animation:
            blocks.append((cursor, index, part.frame_count))
        cursor += part.frame_count
    if linked:
        blocks = [(0, None, total)]
    pieces, hits = [], []
    from clipflow.rendering.interpolation import project_models
    from clipflow.rendering.project_schedule import render_blocks

    def build(block):
        offset, index, length = block
        path, hit, trace = _piece(ws, folder, p, edit, index, length, linked, reuse)
        return path, hit, trace

    with project_models():
        results = render_blocks(blocks, edit, build)
    for (offset, index, length), (path, hit, trace) in zip(blocks, results):
        pieces.append(path)
        hits.append(dict(frame=offset, clip=index, cached=hit, first_input=trace))
    with project_inputs(folder, pieces, p.fps) as inputs:
        if p.animation:
            animated, report["animation"] = _animate(ws, folder, inputs, animation)
            inputs = [animated]
        mix, titles, warnings = _finish(
            ws, folder, p, edit, files, inputs, blocks[0][0], start, end, total, binding
        )
    report["compatibility"].extend(warnings)
    output = folder / "preview.mp4"
    qa = inspect_output(output, start, end, p.fps, anchors, qa_policy or ReviewPolicy())
    if p.audio is None:
        report["editable_audio"] = save_edit_audio(ws, p.edit, folder)
    else:
        report["editable_audio"] = dict(
            state="rendered", path=mix["plan"], version=mix["audio_lock"]["version"],
            roles=[t.role for t in p.audio.tracks], warnings=mix.get("warnings", []),
        )
    report.update(
        output=output.relative_to(ws.root).as_posix(),
        blocks=hits,
        mix=mix,
        titles=titles,
        plan=(folder / "project.json").relative_to(ws.root).as_posix(),
        qa=qa,
    )
    write_json_atomic(folder / "report.json", report, overwrite=False)
    return report
