"""Validate and render an editable project with independent picture and sound."""

import json
import os
import shutil
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from pathlib import Path
from typing import Optional, Union
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.layer import VisualLayer
from clipflow.core.contracts.project import ProjectPlan, ReviewPolicy
from clipflow.core.contracts.sound.audio_timeline import AudioLock
from clipflow.core.files import digest_json, source_signature, write_json_atomic
from clipflow.core.processes import timed_operation
from clipflow.core.workspace import Workspace
from clipflow.editing.project.project_join import copy_pieces, input_args, project_inputs, tagged_bt709
from clipflow.editing.project.qa import inspect_output, trace_block
from clipflow.picture.rendering.commands import (
    BT709_TAGS,
    REENCODED_CRF,
    build_audio_filtergraph,
    final_encoder,
    refuse_hardware,
)
from clipflow.picture.rendering.frame_timeline import timeline_video_parts
from clipflow.picture.rendering.mapped_renderer import validate_dialogue
from clipflow.picture.rendering.renderer import render_preview
from clipflow.sound.mix_revision import read_audio_version
from clipflow.sound.sound_timeline import audio_media, mix_audio, save_edit_audio


@contextmanager
def _stage(seconds, name, **metrics):
    """Time a render stage for the saved report and the optional profile."""
    clock = time.monotonic()
    with timed_operation("project." + name, **metrics):
        yield
    seconds[name] = round(time.monotonic() - clock, 2)


def _run(folder, args):
    result = processes.run(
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
    from clipflow.picture.effects.python.runtime import prepare_python

    edit = p.edit.model_copy(deep=True)
    prepare_python(ws, edit, p.fps)
    for clip in edit.clips:
        clip.asset_path = str(ws.video(clip.asset_path))
    if p.audio:
        if abs(p.audio.duration - total / p.fps) > 1 / p.fps:
            raise ValueError("Match the audio timeline to picture within one frame.")
        for track in p.audio.tracks:
            for event in track.events:
                audio_media(ws, event.path, sfx=track.role == "sfx")
                if event.stem:
                    audio_media(ws, event.stem)
    else:
        edit.music_path = str(audio_media(ws, edit.music_path))
        for line in edit.dialogue_overlays:
            line.asset_path = str(audio_media(ws, line.asset_path))
        validate_dialogue(edit)
    if getattr(edit, "transitions", ()) and edit.transition_fps != p.fps:
        raise ValueError("Transition fps mismatch.")
    if any(m.frame >= total for m in p.markers) or any(
        not a.start < (a.end or total) <= total for a in p.adjustments
    ):
        raise ValueError("Marker or grade outside project.")
    files = {}
    if p.lut:
        path = ws.contained(ws.root / p.lut)
        if path.suffix.lower() != ".cube" or not path.is_file():
            raise ValueError("Expected local .cube file.")
        files["grade.cube"] = path
    return edit, files


def _blocks(edit, parts):
    """Group the timeline into clips that render alone and runs of clips joined by transitions.

    Returns:
        First frame, clip index, tuple of joined clip indices or `None` for a gap, and frame count.
    """
    joined = {step.after_clip for step in edit.transitions}
    blocks, cursor = [], 0
    for part in parts:
        index = part.input_index
        if index is not None and index - 1 in joined:
            offset, members, length = blocks.pop()
            members = members if isinstance(members, tuple) else (members,)
            blocks.append((offset, (*members, index), length + part.frame_count))
        else:
            blocks.append((cursor, index, part.frame_count))
        cursor += part.frame_count
    return blocks


def _linked_cut(cut, members, offset, length, fps):
    """Keep a run of joined clips and move it to its own clock, so other edits leave its cache valid."""
    origin, first = cut.music_start + offset / fps, members[0]

    def local(seconds):
        return min(length / fps, max(0.0, round(seconds - origin, 9)))

    cut.transitions = tuple(
        step.model_copy(update=dict(
            after_clip=step.after_clip - first,
            beat_time=None if step.beat_time is None else local(step.beat_time),
        ))
        for step in cut.transitions if first <= step.after_clip < members[-1]
    )
    cut.clips = [cut.clips[i] for i in members]
    for clip in cut.clips:
        clip.timeline_start, clip.timeline_end = local(clip.timeline_start), local(clip.timeline_end)
    cut.music_start, cut.music_end = 0, length / fps


def _piece(ws, folder, p, edit, index, offset, length, reuse, encoder):
    cut = edit.model_copy(deep=True)
    cut.dialogue_overlays = []
    cut.music_path = "silence.wav"
    linked = isinstance(index, tuple)
    if linked:
        _linked_cut(cut, index, offset, length, p.fps)
    else:
        cut.transitions = ()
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
    key = digest_json([2, cut.model_dump(mode="json"), sources, p.width, p.height, p.fps, encoder])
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
            trace = trace_block(cut, picture, p.width, p.height, p.fps, encoder)
        else:
            render_preview(cut, str(picture), p.width, p.height, p.fps, encoder=encoder)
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
                *encoder,
                "-pix_fmt",
                "yuv420p",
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


def _without_card(encoder, crf):
    """Return x264 settings after a graphics card failed to encode, or `None` when it was not used."""
    if "h264_nvenc" not in encoder:
        return None
    refuse_hardware()
    return final_encoder(crf)


def _sound(ws, folder, p, edit):
    """Render the full project sound and return its mix report and WAV."""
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
                "".join(build_audio_filtergraph(edit, 0, 1)),
                "-map",
                "[outa]",
                "-c:a",
                "pcm_f32le",
                str(master),
            ],
        )
    return mix, master


def _finish(ws, folder, p, edit, files, pieces, origin, start, end, total, sound, binding=None, copied=None):
    """Finish picture and sound. `copied` is a joined picture that needs no more encoding."""
    fps = p.fps
    for name, path in files.items():
        shutil.copyfile(path, folder / name)
    args, labels = [], []
    for i, path in enumerate(pieces):
        args += input_args(path)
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
    mix, master = sound
    if copied is not None:
        _run(folder, [
            "-i", str(copied), "-i", str(master),
            "-filter_complex", f"[1:a]apad,atrim=start={start / fps}:end={end / fps},asetpts=PTS-STARTPTS[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
            "-movflags", "+faststart", "preview.mp4",
        ])
        return mix, []
    args += ["-i", str(master)]
    # Raw YUV pipes lose tags. Restore them on frames before encoder negotiation.
    if binding or (not p.lut and tagged_bt709(clip.asset_path for clip in edit.clips)):
        graph.append("setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
    graph.append(f"trim=start_frame={start - origin}:end_frame={end - origin},setpts=PTS-STARTPTS[v]")
    audio = f"[{len(labels)}:a]apad,atrim=start={start / fps}:end={end / fps},asetpts=PTS-STARTPTS[a]"

    def encode(encoder):
        output = args + [
            "-filter_complex", ",".join(graph) + ";" + audio,
            "-map", "[v]", "-map", "[a]", "-r", str(fps), "-pix_fmt", "yuv420p",
            *encoder, "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart",
        ]
        if not binding:
            _run(folder, [*output, "preview.mp4"])
            return []
        from clipflow.editing.project.project_layers import render_project_layers

        output += ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
        return render_project_layers(folder, binding, start, end, picture_inputs, graded, output)

    encoder = final_encoder(p.crf)
    try:
        warnings = encode(encoder)
    except RuntimeError:
        fallback = _without_card(encoder, p.crf)
        if fallback is None:
            raise
        (folder / "preview.mp4").unlink(missing_ok=True)
        warnings = encode(fallback)
    return mix, warnings


def _animate(ws, folder, pieces, animation):
    """Keep a clean silent base for the animation."""
    from clipflow.picture.animation.snapshots import snapshot
    from clipflow.picture.rendering.animation_video import render_video

    base = folder / "picture.mp4"
    output = folder / "animation.mp4"
    args = []
    for path in pieces:
        args.extend(input_args(path))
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


def load_project_plan(ws: Workspace, name: str, *, allow_edit_snapshot: bool = False) -> ProjectPlan:
    """Load a project document, optionally accepting a timed edit snapshot for inspection."""
    raw = ws.document(name, ".json", 16).read_bytes()
    if allow_edit_snapshot:
        data = json.loads(raw)
        if isinstance(data, dict) and "edit" not in data and data.get("transition_fps"):
            return ProjectPlan.model_validate(dict(edit=data, fps=data["transition_fps"]))
    return ProjectPlan.model_validate_json(raw)


class _ProjectJob:
    """One validated project, ready to inspect, revise or render.

    Creating it checks the plan, sound, animation and layers and fills `report`. No media is rendered.
    """

    def __init__(self, ws: Workspace, plan: Union[ProjectPlan, str], start=0, end=None, *, render=False,
                 qa_policy: Optional[ReviewPolicy] = None, audio_lock: Optional[AudioLock] = None,
                 replacement: tuple[str, str, bool] | None = None):
        self.ws, self.qa_policy = ws, qa_policy
        self.plan = load_project_plan(ws, plan) if isinstance(plan, str) else plan
        lock = self._pin_audio(audio_lock)
        self.parts, self.total = timeline_video_parts(self.plan.edit, self.plan.fps)
        self.start, self.end = start, self.total if end is None else end
        if not self.plan.edit.clips or not 0 <= start < self.end <= self.total:
            raise ValueError("Expected clips and a nonempty frame range within the edit.")
        self.seconds: dict = {}
        with _stage(self.seconds, "prepare", frames=self.total):
            self.edit, self.files = _prepare(ws, self.plan, self.total)
        self.report = self._describe(lock)
        self.animation = self._check_animation(render) if self.plan.animation else None
        if replacement is not None and not self.plan.layers:
            raise ValueError("Project has no visual layers")
        self.binding = self._bind_layers(replacement) if self.plan.layers else None

    def _pin_audio(self, audio_lock) -> Optional[AudioLock]:
        """Put the checked audio version into the plan when the caller or the project pins one."""
        p = self.plan
        if audio_lock and p.audio_lock and audio_lock != p.audio_lock:
            raise ValueError("Project already pins a different audio version.")
        lock = audio_lock or p.audio_lock
        if lock:
            _, checked = read_audio_version(self.ws, lock.path, lock.version)
            if p.audio is not None and p.audio != checked:
                raise ValueError("Project audio differs from the checked plan.")
            self.plan = p.model_copy(update={"audio": checked, "audio_lock": lock})
        return lock

    def _describe(self, lock) -> dict:
        """Start the report with the range, the sound in use and known limits."""
        p = self.plan
        report = dict(
            start=self.start,
            end=self.end,
            total=self.total,
            linked_picture=bool(getattr(self.edit, "transitions", ())),
            sound="AudioTimeline replaces legacy music and overlays" if p.audio else "legacy",
            compatibility=[
                "H.264 preview is lossy with flattened layers. picture_encodes counts its lossy passes.",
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
            report["compatibility"].extend(_audio_warnings(p, self.total))
        if lock:
            report["audio_lock"] = lock.model_dump(mode="json")
        if self.qa_policy is not None:
            report["qa_policy"] = self.qa_policy.model_dump(mode="json")
        return report

    def _check_animation(self, render):
        """Build the animation and refuse a render that would drop an effect."""
        from clipflow.core.contracts.animation import Animation, Rate
        from clipflow.picture.animation.snapshots import needs_masks

        animation = Animation(
            video="picture.mp4", frames=self.total, rate=Rate(numerator=self.plan.fps),
            effects=tuple(self.plan.animation),
        )
        self.report["compatibility"].append("Animation renders the full picture clock even for a range.")
        if render and (blocked := needs_masks(animation)):
            raise ValueError(f"Animation effects need prepared mask frames: {', '.join(blocked)}.")
        return animation

    def _bind_layers(self, replacement):
        """Check layer sources and masks against this exact cut, after replacing one source if asked."""
        from clipflow.picture.overlays.composition_layers import (
            check_alpha_replacement,
            prepare_project_layers,
            prepare_source_replacement,
        )

        ws, p = self.ws, self.plan
        # A timeline mask must not follow different cuts or changed source media.
        sources = {path: source_signature(Path(path)) for path in {c.asset_path for c in self.edit.clips}}
        identity = digest_json([p.edit.model_dump(mode="json"), p.animation, sources, p.width, p.height, p.fps])
        base = VisualLayer(id="base", source_id="@edit:" + identity, duration_frames=self.total)
        scene = Composition(
            id="project", width=p.width, height=p.height,
            fps_num=p.fps, duration_frames=self.total, layers=(base, *p.layers),
        )
        if replacement is None:
            binding = prepare_project_layers(ws, scene)
        else:
            layer_id, source, allow_alpha_loss = replacement
            binding = prepare_project_layers(ws, prepare_source_replacement(ws, scene, layer_id, source))
            check_alpha_replacement(ws, scene, binding[0], layer_id, allow_alpha_loss)
        layers = binding[0].layers
        self.plan = p.model_copy(update={"layers": layers[1:]})
        self.report["layers"] = {
            "order": [layer.id for layer in layers],
            "validation": "sources_and_masks",
            "render_supported": True,
            "mask_source_id": base.source_id,
        }
        self.report["compatibility"].append(
            "Project layers use 8-bit SDR BT.709 after grading. "
            "Untagged inputs are interpreted as BT.709. Layer audio is ignored. No native project layer export."
        )
        return binding

    def save_revision(self, layer_id: str) -> dict:
        """Write the revised plan to a new folder without rendering it."""
        payload = self.plan.model_dump(mode="json")
        encoded = json.dumps(payload, indent=2, allow_nan=False).replace("\n", os.linesep).encode("utf-8")
        if len(encoded) > 16 * 1024 * 1024:
            raise ValueError("Project JSON exceeds 16 MiB")

        path = self.ws.create_run("project-" + uuid4().hex) / "project.json"
        write_json_atomic(path, payload, overwrite=False)
        return {
            **self.report,
            "plan": path.relative_to(self.ws.root).as_posix(),
            "revision": digest_json(payload),
            "layer_id": layer_id,
        }

    def render(self, reuse: bool) -> dict:
        """Render the range, inspect it and save the plan and report beside the video."""
        ws, p, report = self.ws, self.plan, self.report
        self.folder = folder = ws.create_run("project-" + uuid4().hex)
        write_json_atomic(folder / "project.json", p.model_dump(mode="json"), overwrite=False)
        self._write_silence()
        blocks, anchors = self._choose_blocks()
        pieces, rows, sound, once = self._render_pieces(blocks, reuse)
        mix, copied = self._join(pieces, blocks[0][0], sound, once)
        report["picture_encodes"] = 1 if copied else 2
        output = folder / "preview.mp4"
        with _stage(self.seconds, "qa", frames=self.end - self.start):
            qa = inspect_output(output, self.start, self.end, p.fps, anchors, self.qa_policy or ReviewPolicy())
        if p.audio is None:
            report["editable_audio"] = save_edit_audio(ws, p.edit, folder)
        else:
            report["editable_audio"] = dict(
                state="rendered", path=mix["plan"], version=mix["audio_lock"]["version"],
                roles=[t.role for t in p.audio.tracks], warnings=mix.get("warnings", []),
            )
        report.update(
            output=output.relative_to(ws.root).as_posix(),
            blocks=rows,
            mix=mix,
            plan=(folder / "project.json").relative_to(ws.root).as_posix(),
            qa=qa,
            stage_seconds=self.seconds,
        )
        write_json_atomic(folder / "report.json", report, overwrite=False)
        return report

    def _write_silence(self):
        with wave.open(str(self.folder / "silence.wav"), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            for _ in range(int(self.total / self.plan.fps) + 1):
                wav.writeframes(bytes(16000))

    def _choose_blocks(self):
        """Return the blocks this range needs, and the plain clips whose source frames QA can match."""
        whole_picture = self.plan.animation
        anchors, blocks = {}, []
        for cursor, index, length in _blocks(self.edit, self.parts):
            if isinstance(index, int):
                clip = self.edit.clips[index]
                if clip.time_map is None and clip.speed == 1 and not getattr(clip, "effect_stack", None):
                    anchors[cursor] = (index, clip)
            if (cursor < self.end and cursor + length > self.start) or whole_picture:
                blocks.append((cursor, index, length))
        return blocks, anchors

    def _render_pieces(self, blocks, reuse):
        """Render the blocks in parallel while the sound is mixed beside them.

        Returns:
            Piece files, their report rows, the sound future and whether pieces can be copied unchanged.
        """
        from clipflow.editing.project.schedule import render_blocks
        from clipflow.picture.rendering.enhance.interpolation import project_models

        ws, folder, p, edit = self.ws, self.folder, self.plan, self.edit
        # Without effects over the whole picture, each shot is encoded once and then copied into the result.
        whole = blocks[0][0] == self.start and blocks[-1][0] + blocks[-1][2] == self.end
        once = whole and not (p.lut or p.adjustments or p.animation or self.binding)
        # The same settings in both cases let a new layer or grade reuse shots that are already rendered.
        quality = p.crf if once else min(p.crf, REENCODED_CRF)
        encoder = final_encoder(quality)
        # Joined shots share one header, so matching color tags belong in every piece. LUTs keep their untagged input.
        tags = BT709_TAGS if not p.lut and tagged_bt709(clip.asset_path for clip in edit.clips) else ()

        def build(block):
            offset, index, length = block
            clip = edit.clips[index] if isinstance(index, int) else None
            with timed_operation("project.piece", frames=length, linked=isinstance(index, tuple),
                                 retimed=clip is not None and clip.time_map is not None) as timing:
                clock = time.monotonic()
                try:
                    path, hit, trace = _piece(ws, folder, p, edit, index, offset, length, reuse, (*encoder, *tags))
                except RuntimeError:
                    fallback = _without_card(encoder, quality)
                    if fallback is None:
                        raise
                    path, hit, trace = _piece(ws, folder, p, edit, index, offset, length, reuse, (*fallback, *tags))
                timing["cached"] = hit
            return path, hit, trace, round(time.monotonic() - clock, 2)

        # Sound does not depend on picture, so it is mixed beside the shots.
        beside = ThreadPoolExecutor(1, thread_name_prefix="clipflow-sound")
        sound = beside.submit(copy_context().run, _sound, ws, folder, p, edit)
        beside.shutdown(wait=False)
        with _stage(self.seconds, "pieces", blocks=len(blocks)), project_models():
            # Effect frames are float32 RGBA, so larger canvases keep fewer shots in memory.
            results = render_blocks(blocks, edit, build, workers=3 if p.width * p.height <= 1920 * 1088 else 2)
        pieces, rows = [], []
        for (offset, index, _), (path, hit, trace, spent) in zip(blocks, results):
            pieces.append(path)
            block = dict(clip=None, clips=list(index)) if isinstance(index, tuple) else dict(clip=index)
            rows.append(dict(frame=offset, **block, cached=hit, seconds=spent, first_input=trace))
        return pieces, rows, sound, once

    def _join(self, pieces, origin, sound, once):
        """Join the pieces with animation, layers and sound into `preview.mp4`.

        Returns:
            The mix report and whether the picture was copied without another encode.
        """
        folder, p = self.folder, self.plan
        copied = folder / "picture.mp4" if once else None
        if once and not copy_pieces(pieces, copied, p.fps):
            copied = None
        # A copied picture is final, so its pieces are not opened again.
        with nullcontext(pieces) if copied else project_inputs(folder, pieces) as inputs:
            if p.animation:
                with _stage(self.seconds, "animation", frames=self.total):
                    animated, self.report["animation"] = _animate(self.ws, folder, inputs, self.animation)
                inputs = [animated]
            with _stage(self.seconds, "finish", frames=self.end - self.start, layers=len(p.layers)):
                mix, warnings = _finish(
                    self.ws, folder, p, self.edit, self.files, inputs, origin, self.start, self.end, self.total,
                    sound.result(), self.binding, copied,
                )
        self.report["compatibility"].extend(warnings)
        if copied:
            copied.unlink()
        return mix, copied is not None


def render_project(
    ws: Workspace, plan: Union[ProjectPlan, str], render=False, start=0, end=None, reuse=True,
    qa_policy: Optional[ReviewPolicy] = None,
    audio_lock: Optional[AudioLock] = None,
):
    """Validate first. Explicit rendering publishes a snapshot and a frame-range preview."""
    job = _ProjectJob(ws, plan, start, end, render=render, qa_policy=qa_policy, audio_lock=audio_lock)
    return job.render(reuse) if render else job.report


def replace_project_source(
    ws: Workspace,
    plan: Union[ProjectPlan, str],
    layer_id: str,
    source: str,
    allow_alpha_loss: bool = False,
) -> dict:
    """Save a validated project revision without rendering media."""
    job = _ProjectJob(ws, plan, replacement=(layer_id, source, allow_alpha_loss))
    return job.save_revision(layer_id)
