"""Validate and render an editable project with independent picture and sound."""

import errno
import json
import logging
import os
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Optional, Union
from uuid import uuid4

from clipflow.core import processes
from clipflow.core.contracts.project import ProjectPlan, ReviewPolicy
from clipflow.core.contracts.sound.audio_timeline import AudioLock, AudioTimeline
from clipflow.core.files import digest_json, publish_new, source_signature, write_json_atomic
from clipflow.core.hardware import available_memory
from clipflow.core.plans import load_project_plan
from clipflow.core.processes import timed_operation
from clipflow.core.workspace import Workspace
from clipflow.editing import scratch
from clipflow.editing.project.preview import render_picture
from clipflow.editing.project.project_join import (
    copy_pieces,
    input_args,
    project_inputs,
    tagged_bt709,
)
from clipflow.editing.project.qa import inspect_output, trace_block
from clipflow.picture.rendering.commands import (
    BT709_TAGS,
    REENCODED_CRF,
    final_encoder,
    refuse_hardware,
)
from clipflow.picture.rendering.frame_timeline import timeline_video_parts
from clipflow.picture.rendering.mapped_renderer import validate_dialogue
from clipflow.sound.sound_timeline import audio_media, build_edit_audio, mix_audio

logger = logging.getLogger(__name__)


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
        yield "The mix has no music track active. Check any flattened mix."
    if p.edit.dialogue_overlays and "voice" not in roles:
        yield "The mix has no voice track active. Check any flattened mix."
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
    if abs(p.audio.duration - total / p.fps) > 1 / p.fps:
        raise ValueError("Match the audio timeline to picture within one frame.")
    for track in p.audio.tracks:
        for event in track.events:
            audio_media(ws, event.path, sfx=track.role == "sfx")
            if event.stem:
                audio_media(ws, event.stem)
    if edit.transitions and edit.transition_fps != p.fps:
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


def project_spans(plan):
    """Return half-open frame spans with clip indices or gaps, and the total frame count."""
    parts, total = timeline_video_parts(plan.edit, plan.fps)
    spans, cursor = [], 0
    for part in parts:
        end = cursor + part.frame_count
        spans.append((cursor, end, part.input_index))
        cursor = end
    return spans, total


def _blocks(edit, spans):
    """Group the timeline into clips that render alone and runs of clips joined by transitions.

    Returns:
        First frame, clip index, tuple of joined clip indices or `None` for a gap, and frame count.
    """
    joined = {step.after_clip for step in edit.transitions}
    blocks = []
    for start, end, index in spans:
        if index is not None and index - 1 in joined:
            offset, members, _ = blocks.pop()
            members = members if isinstance(members, tuple) else (members,)
            blocks.append((offset, (*members, index), end - offset))
        else:
            blocks.append((start, index, end - start))
    return blocks


MAX_WORKERS = 3
# A 1080p effect shot with its encoder takes up to 0.8 GB. With 2.7 GB free, three shots left 0.7 GB for the
# whole computer and rendered slower than fewer would, so plan for more than the shots themselves need.
MEMORY_PER_SHOT = 1_300_000_000


def shot_limit(workers: int) -> int:
    """Limit simultaneous shots by CPU and by the memory free right now."""
    memory = available_memory()
    fitting = workers if memory is None else max(1, memory // MEMORY_PER_SHOT)
    return min(workers, max(2, (os.cpu_count() or 1) // 4), fitting)


def render_blocks(blocks, edit, build, *, workers=MAX_WORKERS):
    """Render independent shots together and return results in timeline order.

    Retimed shots stay on the calling thread, one at a time. Repeated cuts from one source position also
    run in order, because they may share a cache entry.

    Args:
        blocks: Offset, clip index, clip indices joined by transitions or `None` for a gap, and frame count.
        workers: Most shots rendered at once, including the calling thread. Small CPUs or low memory use
            fewer.

    Raises:
        Exception: The failure of the earliest failing block, as in a sequential render.
    """
    lanes = {}
    for position, (_, index, _) in enumerate(blocks):
        members = () if index is None else index if isinstance(index, tuple) else (index,)
        clip = edit.clips[members[0]] if members else None
        if clip is None:
            key = "gap"
        elif any(edit.clips[i].time_map is not None for i in members):
            key = "retimed"
        else:
            key = (clip.asset_path, clip.source_start)
        lanes.setdefault(key, []).append(position)
    retimed = lanes.pop("retimed", [])
    waiting = deque(lanes.values())
    results, failures, lock = [None] * len(blocks), {}, Lock()

    def run(lane):
        for position in lane:
            with lock:
                # Earlier blocks still run, so the reported failure does not depend on thread timing.
                if failures and position > min(failures):
                    return
            try:
                results[position] = build(blocks[position])
            except BaseException as exc:
                with lock:
                    failures[position] = exc
                    if not isinstance(exc, Exception):
                        failures[-1] = exc
                return

    def drain():
        while True:
            try:
                lane = waiting.popleft()
            except IndexError:  # Another worker took the last lane.
                break
            run(lane)

    helpers = min(shot_limit(workers) - 1, len(waiting) - (not retimed))
    with ThreadPoolExecutor(helpers, thread_name_prefix="clipflow-picture") if helpers > 0 else nullcontext() as pool:
        if pool:
            for _ in range(helpers):
                pool.submit(copy_context().run, drain)
        run(retimed)
        drain()
    if failures:
        raise failures[min(failures)]
    return results


def _plain(clip):
    """Only unchanged source frames can be matched by QA."""
    return clip.speed == 1 and clip.time_map is None and not clip.framing and not clip.effect_stack


PICTURE_CACHE_BYTES = 1024**3
# A render that runs beside this one may already have chosen a shot without opening it yet.
_SHOT_IN_USE_SECONDS = 3600


def _keep_shot(cache, key, picture, trace):
    """Move a rendered shot into the cache, so removing old project folders does not lose it.

    Returns:
        The shot's new place, or its old one when the cache cannot take it.
    """
    stored = cache.with_suffix(".mp4")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(picture, stored)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copyfile(picture, stored)
            picture.unlink()
        write_json_atomic(cache, dict(key=key, signature=source_signature(stored), trace=trace), overwrite=True)
    except OSError as error:  # A full disk or a reader holding the older copy. The render itself is fine.
        logger.warning("Shot not cached: %s", error)
        return picture if picture.is_file() else stored
    return stored


def _trim_pictures(ws, limit=PICTURE_CACHE_BYTES):
    """Drop the shots unused for the longest time once they take too much of the disk."""
    folder = ws.cache_path("picture")
    if not folder.is_dir():
        return
    shots = []
    for entry in folder.glob("*.json"):
        try:
            shots.append((entry.stat().st_mtime, entry.with_suffix(".mp4").stat().st_size, entry))
        except FileNotFoundError:  # Entries of older versions point into a project folder.
            entry.unlink(missing_ok=True)
    total = sum(size for _, size, _ in shots)
    # A nearly full disk keeps a smaller cache.
    limit = min(limit, (total + shutil.disk_usage(folder).free) // 2)
    for used, size, entry in sorted(shots):
        if total <= limit or time.time() - used < _SHOT_IN_USE_SECONDS:
            break
        entry.with_suffix(".mp4").unlink(missing_ok=True)
        entry.unlink(missing_ok=True)
        total -= size


def _piece(ws, folder, p, edit, block, reuse, encoder):
    offset, index, length = block
    duration = length / p.fps
    # Copy only this block. Copying the whole edit per shot is quadratic in the number of clips.
    # A fixed music path keeps picture cache keys independent of the soundtrack.
    cut = edit.model_copy(update=dict(music_start=0, music_end=duration, dialogue_overlays=[],
                                      music_path="silence.wav", transitions=(), clips=[]))
    ordinary = False
    if isinstance(index, tuple):
        origin, first = edit.music_start + offset / p.fps, index[0]

        def local(seconds):
            return min(duration, max(0.0, round(seconds - origin, 9)))

        cut.transitions = tuple(
            step.model_copy(deep=True, update=dict(
                after_clip=step.after_clip - first, beat_time=None if step.beat_time is None else local(step.beat_time)))
            for step in edit.transitions if first <= step.after_clip < index[-1]
        )
        for i in index:
            clip = edit.clips[i]
            cut.clips.append(clip.model_copy(deep=True, update=dict(
                timeline_start=local(clip.timeline_start), timeline_end=local(clip.timeline_end))))
    elif index is not None:
        clip = edit.clips[index]
        cut.clips = [clip.model_copy(deep=True, update=dict(timeline_start=0, timeline_end=duration))]
        ordinary = _plain(clip)
    sources = {c.asset_path: source_signature(Path(c.asset_path)) for c in cut.clips}
    key = digest_json([2, cut.model_dump(mode="json"), sources, p.width, p.height, p.fps, encoder])
    cache = ws.cache_path("picture", key + ".json")
    if reuse and cache.is_file():
        try:
            saved = json.loads(cache.read_bytes())
            picture = cache.with_suffix(".mp4")
            if saved["key"] == key and source_signature(picture) == saved["signature"]:
                if not ordinary or saved.get("trace"):
                    os.utime(cache)  # The least recently used shots go first.
                    return picture, True, saved.get("trace")
        except (OSError, KeyError, ValueError, TypeError):
            pass
    picture = folder / (uuid4().hex + ".mp4")
    trace = None
    if cut.clips:
        if ordinary:
            trace = trace_block(cut, picture, p.width, p.height, p.fps, encoder)
        else:
            render_picture(cut, str(picture), p.width, p.height, p.fps, encoder=encoder)
    else:
        _run(folder, [
            "-f", "lavfi", "-i", f"color=black:s={p.width}x{p.height}:r={p.fps}",
            "-frames:v", str(length), *encoder, "-pix_fmt", "yuv420p", str(picture),
        ])
    if reuse:
        picture = _keep_shot(cache, key, picture, trace)
    return picture, False, trace


def _encode(run, encoder, crf, partial=None):
    """Retry a failed hardware encode once with x264."""
    try:
        return run(encoder)
    except RuntimeError:
        if "h264_nvenc" not in encoder:
            raise
        refuse_hardware()
        fallback = final_encoder(crf)
        if partial is not None:
            partial.unlink(missing_ok=True)
        return run(fallback)


def _sound(ws, p):
    """Render the timeline and verify any pinned master before muxing."""
    mix = mix_audio(ws, p.audio)
    if p.audio_lock and mix["audio_lock"]["master_sha256"] != p.audio_lock.master_sha256:
        raise ValueError("Rendered WAV differs from the checked master. Review sources and mix again.")
    return mix, ws.audio(mix["master"])


def _concat(pieces, fps, origin):
    """Put the joined picture on the project frame clock."""
    args = [arg for path in pieces for arg in input_args(path)]
    labels = "".join(f"[{i}:v]" for i in range(len(pieces)))
    return args, f"{labels}concat=n={len(pieces)}:v=1:a=0,settb=1/{fps},setpts={origin}"


def _animate(ws, folder, pieces, animation, output):
    """Keep a clean silent base for the animation."""
    from clipflow.picture.animation.snapshots import snapshot
    from clipflow.picture.rendering.animation_video import render_video

    base = folder / "picture.mp4"
    fps = animation.rate.numerator
    args, graph = _concat(pieces, fps, "N")
    _run(folder, [
        *args, "-filter_complex", graph + "[v]", "-map", "[v]", "-an", "-r", str(fps),
        "-c:v", "libx264", "-crf", "0", str(base),
    ])
    bound = animation.model_copy(update={"video": base.relative_to(ws.root).as_posix()})
    details = snapshot(folder, bound)
    render_video(base, output, bound, include_audio=False)
    return output, details


def with_checked_audio(ws, plan: ProjectPlan, audio_lock: Optional[AudioLock] = None) -> ProjectPlan:
    """Resolve pinned, inline or cut audio in order and reject conflicting plans."""
    if audio_lock and plan.audio_lock and audio_lock != plan.audio_lock:
        raise ValueError("Project already pins a different audio version.")
    lock = audio_lock or plan.audio_lock
    if not lock:
        if plan.audio is not None:
            return plan
        validate_dialogue(plan.edit)
        return plan.model_copy(update={"audio": build_edit_audio(plan.edit)})
    source = ws.contained(ws.root / lock.path)
    if source.name != "audio.json" or not source.is_file():
        raise ValueError("Expected a workspace audio.json file.")
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != lock.version:
        raise ValueError("Audio plan version conflict.")
    checked = AudioTimeline.model_validate(json.loads(raw))
    if plan.audio is not None and checked != plan.audio:
        raise ValueError("Project audio differs from the checked plan.")
    return plan.model_copy(update={"audio": checked, "audio_lock": lock})


class _ProjectJob:
    """One validated project, ready to inspect, revise or render.

    Creating it checks the plan, sound and animation and fills `report`. No media is rendered.
    """

    def __init__(self, ws: Workspace, plan: Union[ProjectPlan, str], start=0, end=None, *, render=False,
                 qa_policy: Optional[ReviewPolicy] = None, audio_lock: Optional[AudioLock] = None):
        self.ws, self.qa_policy = ws, qa_policy
        if isinstance(plan, str):
            plan = load_project_plan(ws, plan)
        self.derived_audio = not (plan.audio or plan.audio_lock or audio_lock)
        self.plan = with_checked_audio(ws, plan, audio_lock)
        self.spans, self.total = project_spans(self.plan)
        self.start, self.end = start, self.total if end is None else end
        if not self.plan.edit.clips or not 0 <= start < self.end <= self.total:
            raise ValueError("Expected clips and a nonempty frame range within the edit.")
        self.seconds: dict = {}
        with _stage(self.seconds, "prepare", frames=self.total):
            self.edit, self.files = _prepare(ws, self.plan, self.total)
        self.report = self._describe()
        self.animation = self._check_animation(render) if self.plan.animation else None

    def _describe(self) -> dict:
        """Start the report with the range, the sound in use and known limits."""
        p = self.plan
        report = dict(
            start=self.start,
            end=self.end,
            total=self.total,
            linked_picture=bool(self.edit.transitions),
            sound="AudioTimeline",
            compatibility=[
                "H.264 preview is lossy. picture_encodes counts its lossy passes.",
                "Full mix and title clocks retained even for ranges. Check speech across retimes manually.",
                "Markers are metadata. Source PTS matches are estimates, not lip-sync measurements.",
            ],
        )
        assert p.audio is not None
        report["audio_tracks"] = [
            dict(name=t.name, role=t.role, muted=t.muted, events=len(t.events))
            for t in p.audio.tracks
        ]
        if not self.derived_audio:
            report["replaced_audio"] = dict(music=p.edit.music_path,
                                            dialogue_events=len(p.edit.dialogue_overlays))
        report["compatibility"].extend(_audio_warnings(p, self.total))
        if p.audio_lock:
            report["audio_lock"] = p.audio_lock.model_dump(mode="json")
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

    def _snapshot(self) -> dict:
        """Keep default audio linked to the edit when saving a project revision."""
        plan = self.plan.model_copy(update={"audio": None}) if self.derived_audio else self.plan
        return plan.model_dump(mode="json")

    def render(self, reuse: bool) -> dict:
        """Render the range, inspect it and save the plan and report beside the video."""
        ws, p, report = self.ws, self.plan, self.report
        self.folder = folder = ws.create_run("project-" + uuid4().hex)
        write_json_atomic(folder / "project.json", self._snapshot(), overwrite=False)
        blocks, anchors = self._choose_blocks()
        with scratch.temporary_work(ws.root) as temporary:
            pieces, rows, sound, once = self._render_pieces(blocks, reuse, temporary)
            mix, copied = self._join(pieces, blocks[0][0], sound, once, temporary)
        try:
            _trim_pictures(ws)
        except OSError as error:  # Another render may still read a shot.
            logger.warning("Shot cache not trimmed: %s", error)
        report["picture_encodes"] = 1 if copied else 2
        output = folder / "preview.mp4"
        with _stage(self.seconds, "qa", frames=self.end - self.start):
            qa = inspect_output(output, self.start, self.end, p.fps, anchors, self.qa_policy or ReviewPolicy())
        assert p.audio is not None
        report["editable_audio"] = dict(
            state="rendered", path=mix["plan"], version=mix["audio_lock"]["version"],
            roles=[t.role for t in p.audio.tracks], warnings=mix.get("warnings", []),
        )
        report.update(output=output.relative_to(ws.root).as_posix(), blocks=rows, mix=mix,
                      plan=(folder / "project.json").relative_to(ws.root).as_posix(), qa=qa, stage_seconds=self.seconds)
        write_json_atomic(folder / "report.json", report, overwrite=False)
        return report

    def _choose_blocks(self):
        """Return the blocks this range needs, and the plain clips whose source frames QA can match."""
        anchors, blocks = {}, []
        for cursor, index, length in _blocks(self.edit, self.spans):
            if isinstance(index, int) and _plain(clip := self.edit.clips[index]):
                anchors[cursor] = (index, clip)
            if (cursor < self.end and cursor + length > self.start) or self.plan.animation:
                blocks.append((cursor, index, length))
        return blocks, anchors

    def _render_pieces(self, blocks, reuse, temporary):
        """Render the blocks in parallel while the sound is mixed beside them.

        Returns:
            Piece files, their report rows, the sound future and whether pieces can be copied unchanged.
        """
        from clipflow.picture.rendering.enhance.interpolation import project_models

        ws, p, edit = self.ws, self.plan, self.edit
        # Without effects over the whole picture, each shot is encoded once and then copied into the result.
        whole = blocks[0][0] == self.start and blocks[-1][0] + blocks[-1][2] == self.end
        once = whole and not (p.lut or p.adjustments or p.animation)
        # The same settings in both cases let a new grade reuse shots that are already rendered.
        quality = p.crf if once else min(p.crf, REENCODED_CRF)
        encoder = final_encoder(quality)
        # Joined shots share one header, so matching color tags belong in every piece. LUTs keep their untagged input.
        self.tags = BT709_TAGS if not p.lut and tagged_bt709(clip.asset_path for clip in edit.clips) else ()

        def build(block):
            _, index, length = block
            clip = edit.clips[index] if isinstance(index, int) else None
            with timed_operation("project.piece", frames=length, linked=isinstance(index, tuple),
                                 retimed=clip is not None and clip.time_map is not None) as timing:
                clock = time.monotonic()

                def encode(settings):
                    return _piece(ws, temporary, p, edit, block, reuse, (*settings, *self.tags))

                path, hit, trace = _encode(encode, encoder, quality)
                timing["cached"] = hit
            return path, hit, trace, round(time.monotonic() - clock, 2)

        # Sound does not depend on picture, so it is mixed beside the shots.
        beside = ThreadPoolExecutor(1, thread_name_prefix="clipflow-sound")
        sound = beside.submit(copy_context().run, _sound, ws, p)
        beside.shutdown(wait=False)
        with _stage(self.seconds, "pieces", blocks=len(blocks)), project_models():
            # Effect frames are float32 RGBA, so larger canvases keep fewer shots in memory.
            results = render_blocks(blocks, edit, build, workers=MAX_WORKERS if p.width * p.height <= 1920 * 1088 else 2)
        pieces, rows = [], []
        for (offset, index, _), (path, hit, trace, spent) in zip(blocks, results):
            pieces.append(path)
            block = dict(clip=None, clips=list(index)) if isinstance(index, tuple) else dict(clip=index)
            rows.append(dict(frame=offset, **block, cached=hit, seconds=spent, first_input=trace))
        return pieces, rows, sound, once

    def _join(self, pieces, origin, sound, once, temporary):
        """Join the pieces with animation and sound into `preview.mp4`.

        Returns:
            The mix report and whether the picture was copied without another encode.
        """
        folder, p = self.folder, self.plan
        copied = temporary / "picture.mp4" if once else None
        if copied and not copy_pieces(pieces, copied, p.fps):
            copied = None
        # A copied picture is final, so its pieces are not opened again.
        with nullcontext(pieces) if copied else project_inputs(temporary, pieces) as inputs:
            if p.animation:
                with _stage(self.seconds, "animation", frames=self.total):
                    animated, self.report["animation"] = _animate(
                        self.ws, folder, inputs, self.animation, temporary / "animation.mp4")
                inputs = [animated]
            with _stage(self.seconds, "finish", frames=self.end - self.start):
                preview = temporary / "preview.mp4"
                mix = self._finish(inputs, origin, sound.result(), copied, preview)
                publish_new(preview, folder / "preview.mp4")
        return mix, copied is not None

    def _finish(self, pieces, origin, sound, copied, preview):
        """Finish picture and sound. A copied picture needs only its soundtrack."""
        p, folder = self.plan, self.folder
        fps, start, end = p.fps, self.start, self.end
        mix, master = sound
        for name, path in self.files.items():
            shutil.copyfile(path, folder / name)
        audio = f"apad,atrim=start={start / fps}:end={end / fps},asetpts=PTS-STARTPTS[a]"
        mux = ["-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart"]
        if copied is not None:
            _run(folder, [
                "-i", str(copied), "-i", str(master), "-filter_complex", f"[1:a]{audio}",
                "-map", "0:v", "-map", "[a]", "-c:v", "copy", *mux, str(preview),
            ])
            return mix

        args, concat = _concat(pieces, fps, f"N+{origin}")
        graph = [concat]
        if p.lut:
            graph.append("lut3d=grade.cube")
        for a in p.adjustments:
            graph.append(
                f"eq=contrast={a.contrast}:brightness={a.brightness}:saturation={a.saturation}:"
                f"gamma={a.gamma}:enable='between(t,{a.start / fps - 0.000001},{(a.end or self.total) / fps - 0.000001})'"
            )
        args += ["-i", str(master)]
        # Raw YUV pipes lose tags. Restore them on frames before encoder negotiation.
        if self.tags:
            graph.append("setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
        graph.append(f"trim=start_frame={start - origin}:end_frame={end - origin},setpts=PTS-STARTPTS[v]")
        audio_input = len(pieces)

        def encode(encoder):
            output = args + [
                "-filter_complex", ",".join(graph) + f";[{audio_input}:a]{audio}",
                "-map", "[v]", "-map", "[a]", "-r", str(fps), "-pix_fmt", "yuv420p",
                *encoder, *mux,
            ]
            _run(folder, [*output, str(preview)])

        _encode(encode, final_encoder(p.crf), p.crf, preview)
        return mix


def render_project(
    ws: Workspace, plan: Union[ProjectPlan, str], render=False, start=0, end=None, reuse=True,
    qa_policy: Optional[ReviewPolicy] = None,
    audio_lock: Optional[AudioLock] = None,
):
    """Validate first. Explicit rendering publishes a snapshot and a frame-range preview."""
    job = _ProjectJob(ws, plan, start, end, render=render, qa_policy=qa_policy, audio_lock=audio_lock)
    return job.render(reuse) if render else job.report
