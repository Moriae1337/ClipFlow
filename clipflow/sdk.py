"""Record custom Python edits and effect ranges for later reuse."""

import json
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import asdict
from fractions import Fraction
from functools import wraps
from inspect import signature
from math import isfinite
from pathlib import Path
from typing import Literal
from weakref import WeakSet

from clipflow.core.contracts.effects.custom_vfx import VFXContext, VFXParams
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.transition import Transition, TransitionWindow
from clipflow.core.files import file_digest
from clipflow.core.workspace import Workspace
from clipflow.editing.project import edit_sources
from clipflow.editing.project.script_render import render_script
from clipflow.live.review import journal
from clipflow.picture.effects import basic as fx  # noqa: F401  Scripts import it from here.
from clipflow.picture.effects.pixel_lab import check_pixel_code as check_pixel_code
from clipflow.picture.effects.python import python_trials
from clipflow.picture.effects.python.python_effect import check_custom_vfx as check_custom_vfx
from clipflow.picture.effects.python.python_effect import render_custom_frame
from clipflow.picture.effects.python.python_library import CustomVFXLibrary as CustomVFXLibrary
from clipflow.picture.effects.python.python_trials import trusted_source
from clipflow.picture.effects.single_frame import effect as effect
from clipflow.picture.effects.single_frame import effect_index as effect_index
from clipflow.picture.graphics import authoring, page_video
from clipflow.picture.overlays import index, packages
from clipflow.picture.overlays.generator import check_custom_overlay as check_custom_overlay
from clipflow.picture.overlays.generator import render_overlay_draft as render_overlay_draft
from clipflow.picture.overlays.generator import render_overlay_frame as render_overlay_frame
from clipflow.picture.overlays.packages import checkout_overlay
from clipflow.picture.rendering.raster.draw_temporal import echo as echo
from clipflow.picture.rendering.raster.draw_temporal import pixel_motion_blur as pixel_motion_blur
from clipflow.picture.rendering.raster.draw_temporal import trails as trails


@contextmanager
def _server_stderr(stream):
    """Give the child a file descriptor and replay diagnostics to in-memory streams on exit."""
    if stream is not None:
        try:
            stream.fileno()
        except (AttributeError, OSError, ValueError):
            from shutil import copyfileobj
            from tempfile import TemporaryFile

            with TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log:
                try:
                    yield log
                finally:
                    log.seek(0)
                    copyfileobj(log, stream)
            return
    yield stream


@asynccontextmanager
async def editing_session(workspace, *, timeout=2400):
    """Reuse a local MCP session and its models across calls.

    Args:
        timeout: Maximum seconds per response, including long renders.

    Returns:
        An async context manager yielding an initialized MCP ClientSession.
    """
    import os
    import sys
    from datetime import timedelta

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = Workspace(Path(workspace)).root
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive timeout in seconds")
    env = {key: value for key, value in os.environ.items()
           if key.startswith("CLIPFLOW_") or key in {
               "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TORCH_HOME", "SENTENCE_TRANSFORMERS_HOME",
               "LOCALAPPDATA", "APPDATA", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES",
           }}
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "clipflow.agent.mcp_server", "--workspace", str(root)], env=env
    )
    with _server_stderr(sys.stderr) as log:
        async with stdio_client(server, errlog=log) as streams:
            async with ClientSession(*streams, read_timeout_seconds=timedelta(seconds=timeout)) as session:
                await session.initialize()
                yield session


def _logged(operation, *, load_settings=False):
    """Keep workspace operations in Live without recording script code or generator parameters."""
    parameters = signature(operation)

    @wraps(operation)
    def run(*args, **kwargs):
        fields = parameters.bind(*args, **kwargs).arguments
        subject = next((fields[key] for key in ("video", "output", "path", "scene", "slug") if key in fields), None)
        with journal.sdk_activity(fields["workspace"], operation.__name__, subject):
            if load_settings:
                from clipflow.setup import settings

                settings.apply()  # Plain scripts need the installed paths for HyperFrames and GSAP.
            return operation(*args, **kwargs)

    return run


prepare_python_trial = _logged(python_trials.prepare_python_trial)
prepare_graphics_scene = _logged(authoring.prepare_graphics_scene)
save_graphics_overlay = _logged(packages.save_graphics_overlay)
save_overlay_generator = _logged(packages.save_overlay_generator)
create_graphics_scene = _logged(authoring.create_graphics_scene, load_settings=True)
render_page = _logged(page_video.render_page, load_settings=True)
index_assets = _logged(index.index_assets)


@_logged
def render_sfx_draft(workspace, render, parameters, *, title, description, tags, seed=0, peak_db=-12):
    """Render a reviewed standalone Python generator twice and save a repeatable WAV draft."""
    from clipflow.sound.sfx.custom import render_sfx_draft as draft

    return draft(workspace, render, parameters, title=title, description=description,
                 tags=tags, seed=seed, peak_db=peak_db)


@_logged
def save_sfx_generator(workspace, path: str, *, personal=False, check_only=False):
    """Publish an SDK draft to the project or personal sound library."""
    from clipflow.sound.sfx.custom import publish_sfx

    return publish_sfx(Workspace(Path(workspace)), path, personal, check_only)


@_logged
def checkout_sfx_source(workspace, path: str) -> dict:
    """Copy verified generator source and controls without executing code."""
    from clipflow.sound.sfx.custom import checkout_sfx

    return checkout_sfx(Workspace(Path(workspace)), path)


@_logged
def checkout_overlay_source(workspace, path: str) -> dict:
    """Copy a verified editable overlay into a fresh workspace run without executing it."""
    return checkout_overlay(Workspace(Path(workspace)), path)


@_logged
def render_overlay_variant(workspace, path: str, parameters: dict) -> dict:
    """Render changes to a host-approved graphics package and return its local media path."""
    from clipflow.picture.trials.adaptive import host_grants, render_variant

    return render_variant(Workspace(Path(workspace)), path, parameters, host_grants())


@_logged
def save_style(workspace, **options) -> dict:
    """Save a style and its references in the shared Library."""
    from clipflow.editing.styles import SaveStyle
    from clipflow.editing.styles import save_style as save

    return save(Workspace(Path(workspace)), SaveStyle.model_validate(options))


@_logged
def visual_catalog(workspace, intent: str, *, images=False, **filters):
    """Search the workspace and shared visual library for a reusable audition page."""
    from clipflow.picture.trials.visual_catalog import catalog

    return catalog(Workspace(Path(workspace)), intent=intent, images=images, **filters)


@_logged
def audition(
    workspace, video: str, start_frame: int, duration_frames: int, candidates: list | None = None, *,
    intent: str | None = None, catalog_page: dict | None = None, cut_frame: int | None = None,
    images: bool = True, movie: bool = False, overlay: dict | None = None,
    include_draft_settings: bool = False, combine: bool | None = None, adapt: dict | None = None,
) -> dict:
    """Compare visual treatments on source frames without recording a placement.

    Args:
        candidates: One to three effect IDs, stacks or drafts. Omit to preview shot effects by intent.
        intent: Describe a shot effect or find a matching overlay for explicit candidates.
        catalog_page: Reuse a catalog response to find overlays without another search.

    Returns:
        Candidate settings, JPEG bytes in sheets and an optional silent comparison path.
    """
    from clipflow.picture.trials.adaptive import Adaptation, host_grants
    from clipflow.picture.trials.context import BlendSource, trial_context
    from clipflow.picture.trials.visual_audition import audition as compare

    if type(start_frame) is not int or start_frame < 0 or type(duration_frames) is not int or not 3 <= duration_frames <= 60:
        raise ValueError("Use a nonnegative start_frame and 3 to 60 frames.")
    if cut_frame is not None and type(cut_frame) is not int:
        raise ValueError("Use an integer cut_frame.")
    if intent is not None and catalog_page is not None:
        raise ValueError("Supply intent or catalog_page, not both.")
    if candidates is None:
        if not intent or not intent.strip():
            raise ValueError("Describe the shot effect in intent or supply candidates.")
        if cut_frame is not None or overlay is not None or adapt is not None or combine:
            raise ValueError("Use explicit candidates for cuts, overlays, adaptations or combinations.")
    elif not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
        raise ValueError("Choose one to three candidates.")

    keys = []
    for item in candidates or ():
        if isinstance(item, EffectStack):
            item = item.model_dump(mode="json", exclude_unset=True)
        if not isinstance(item, (str, dict)):
            raise ValueError("Use effect IDs, stacks or candidate objects.")
        if isinstance(item, dict) and "kind" in item and not item.keys() & {"effects", "recipe", "duration_frames"}:
            item = dict(effects=[item])
        keys.append(item)
    ws = Workspace(Path(workspace))
    if keys and intent and combine is None and cut_frame is None and (images or movie):
        catalog_page = visual_catalog(workspace, intent)
    context = trial_context(catalog_page) if catalog_page is not None else None
    return compare(
        ws, str(video), start_frame, duration_frames, keys,
        cut_frame=cut_frame, images=images, movie=movie,
        overlay=BlendSource.model_validate(overlay) if overlay is not None else None,
        include_draft_settings=include_draft_settings, combine=combine,
        context=context, adapt=Adaptation.model_validate(adapt) if adapt is not None else None,
        grants=host_grants(), intent=intent if candidates is None else None,
    )


_recorders: WeakSet = WeakSet()


def _take_cues() -> list:
    """Hand over the effects recorded in this process since the last call, as JSON rows."""
    rows = []
    for recorder in _recorders:
        rows += [cue.model_dump(mode="json") for cue in recorder.cues.values()]
        recorder.cues = {}
    return rows


class EditSources:
    """Snapshot the entry script and named helpers before rendering.

    Args:
        workspace: Root also used by the ClipFlow MCP server.
        script: Entry script relative to the workspace or an absolute path inside it.
        fps: Output frames per second.
    """

    @staticmethod
    def script_directory(workspace, edit: str) -> Path:
        """Create the conventional working directory for a named edit."""
        ws = Workspace(Path(workspace))
        if not edit.strip() or edit in (".", "..") or any(c in edit for c in "/\\:"):
            raise ValueError("Expected a single edit folder name.")
        path = ws.direct(ws.root / "output" / edit / "scripts")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def __init__(self, workspace, script, *, fps, helpers=()):
        self.workspace = Workspace(Path(workspace))
        if type(fps) not in (int, float) or not isfinite(fps) or fps <= 0:
            raise ValueError("Specify the output fps.")
        self.fps = fps
        self.files = edit_sources.snapshot_scripts(self.workspace, [str(script), *map(str, helpers)])
        self.cues = {}
        _recorders.add(self)

    def render(self, draw, frame_count: int, video, *, audio=None, cuts=(), together=(), changed=None, base=None,
               workers=None, crf=14) -> dict:
        """Draw a whole film in several processes, then add its sound; call `finish` afterwards.

        Args:
            draw: A top-level function of the saved script: `draw(frame_number)` returns a BGR uint8 image.
                Load pictures inside it through `functools.lru_cache`, since every process loads its own.
            video: Output path inside the workspace.
            cuts: First frames of new shots.
            together: `[start, end)` ranges whose frames use earlier frames of the same range.
            changed: `[start, end)` ranges to redraw in a new version; `[]` changes only the sound.
            base: The earlier video to keep the other frames from, `video` itself by default.
            workers: Number of processes, chosen by processor and memory when omitted.

        Returns:
            `frames`, `redrawn`, `workers` and `seconds`.
        """
        ws = self.workspace
        own = dict(self.cues)
        with journal.sdk_activity(ws.root, "render", video) as progress:
            report = render_script(
                draw, frame_count, ws.direct(ws.root / str(video)), fps=self.fps,
                audio=ws.contained(ws.root / str(audio)) if audio else None,
                cuts=cuts, together=together, changed=changed, base=ws.video(str(base), allow_generated=True) if base else None,
                workers=workers, crf=crf, collect=_take_cues, progress=progress,
            )
            self.cues = own
            for row in report.pop("notes"):
                self._record((_PythonCue if "python_id" in row else edit_sources.Cue).model_validate_json(json.dumps(row)))
            return report

    def audition(self, video, start_frame, duration_frames, candidates=None, **options):
        """Preview candidates in this workspace without adding cues to the edit."""
        return audition(self.workspace.root, video, start_frame, duration_frames, candidates, **options)

    def render_overlay_variant(self, path: str, parameters: dict) -> dict:
        """Render an approved template once for use in multiple trials or placements."""
        return render_overlay_variant(self.workspace.root, path, parameters)

    @contextmanager
    def overlay(
        self, path: str, start_frame: int, duration_frames: int, *, peak_frame: int | None = None,
        blend_mode: str = "normal", opacity=0.5, source_start_seconds: float | None = None,
        effects: dict | EffectStack | None = None,
    ):
        """Yield a streaming overlay for increasing output frames in an OpenCV loop.

        Args:
            peak_frame: Absolute output accent. Explicit source seconds override automatic timing.

        Returns:
            A callable taking (BGR uint8 image, output frame) and returning a BGR image.
        """
        import numpy as np

        from clipflow.picture.overlays.assets import materialize
        from clipflow.picture.overlays.overlay_timing import overlay_plan
        from clipflow.picture.trials.context import BlendSource

        if type(start_frame) is not int or start_frame < 0 or type(duration_frames) is not int or duration_frames < 1:
            raise ValueError("Use a nonnegative start frame and positive frame count.")
        options = {} if source_start_seconds is None else {"source_start_seconds": source_start_seconds}
        source = BlendSource(path=str(path), peak_frame=peak_frame, opacity=opacity, **options)
        if effects is not None:
            effects = EffectStack.model_validate(effects)
        rate = Fraction(str(self.fps)).limit_denominator(1000000)
        process = shape = None
        previous = -1
        with ExitStack() as resources:
            def apply(bgr, frame):
                nonlocal process, shape, previous
                if resources_closed:
                    raise RuntimeError("Use the overlay inside its context.")
                if type(frame) is not int:
                    raise ValueError("Expected an integer output frame.")
                local = frame - start_frame
                if not 0 <= local < duration_frames:
                    return bgr
                if local <= previous:
                    raise ValueError("Apply the overlay in increasing frame order.")
                if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
                    raise ValueError("Expected an OpenCV BGR uint8 frame.")
                if process is None:
                    file = materialize(self.workspace, source.path)
                    reference = file.relative_to(self.workspace.root).as_posix()
                    shape = bgr.shape
                    position, reader = overlay_plan(
                        file, rate, shape[1], shape[0], start_frame,
                        duration_frames, blend_mode, source, effects,
                    )
                    process, _ = resources.enter_context(reader)
                    apply.source_start_seconds = position
                    apply.path = reference
                if shape != bgr.shape:
                    raise ValueError("Keep the same frame dimensions throughout the overlay.")
                result = process(bgr[..., ::-1].astype(np.float32) / 255, local)
                if previous < 0:
                    self.track("overlay:" + Path(apply.path).name[:110], start_frame, duration_frames)
                previous = local
                return np.ascontiguousarray(np.rint(result[..., ::-1].clip(0, 1) * 255).astype(np.uint8))

            resources_closed = False
            try:
                yield apply
            finally:
                resources_closed = True

    def track(self, name: str, start_frame: int, duration_frames: int, stack: EffectStack | None = None):
        """Record one effect on the zero-based output clock."""
        cue = edit_sources.Cue(
            name=name, start_frame=start_frame, duration_frames=duration_frames, stack=stack
        )
        return self._record(cue)

    def _record(self, cue):
        key = (cue.name, cue.start_frame)
        if self.cues.setdefault(key, cue) != cue:
            raise ValueError("Use a distinct name for overlapping effects at the same start.")
        return cue

    def python_effect(self, effect_id: str, render, params: VFXParams) -> "PythonEffect":
        """Bind a trusted function once and archive its package source before rendering."""
        if not isinstance(params, VFXParams):
            raise TypeError("Expected VFXParams.")
        settings = type(params).model_validate_json(params.model_dump_json())
        if settings != params:
            raise ValueError("Effect settings did not survive a JSON round trip.")
        code = trusted_source(self.workspace, effect_id, render)
        source = edit_sources.snapshot_effect(self.workspace, code)
        if not any(item["sha256"] == source["sha256"] for item in self.files):
            self.files.append(source)
        return PythonEffect(self, effect_id, render, settings, source["sha256"])

    def render_stack(
        self, layer, stack: EffectStack, frame: int, *, name: str, start_frame: int, frame_count: int
    ):
        """Render an active output frame and register the whole stack once."""
        from clipflow.picture.rendering.raster.stack_cpu import render_stack

        local = frame - start_frame
        if not 0 <= local < frame_count:
            raise ValueError("Frame outside the effect interval.")
        result = render_stack(layer, stack, local, frame_count=frame_count)
        self.track(name, start_frame, frame_count, stack)
        return result

    def finish(self, video):
        """Bind the effects manifest to a finished video."""
        ws = self.workspace
        with journal.sdk_activity(ws.root, "finish", video):
            path = ws.video(str(video), allow_generated=True)
            name = path.relative_to(ws.root).as_posix()
            manifest = edit_sources.bind(
                ws, name, file_digest(path), self.files, self.fps, self.cues.values()
            )
            return dict(video=name, manifest=manifest)


class _PythonCue(edit_sources.Cue):
    python_id: str
    source_sha256: str
    params: dict
    role: Literal["shot", "outgoing", "incoming", "post"]
    transition: dict | None = None
    window: dict | None = None


class PythonEffect:
    """Apply a verified single-input function on an output-frame clock via EditSources."""

    def __init__(self, recorder, effect_id, render, settings, digest):
        self._recorder = recorder
        self._id = effect_id
        self._render = render
        self._params = settings
        self._digest = digest
        self._checked = set()

    def _apply(self, layer, frame, cue):
        height, width = layer.shape[:2]
        ctx = VFXContext(
            width=width,
            height=height,
            fps=self._recorder.fps,
            frame=frame - cue.start_frame,
            frame_count=cue.duration_frames,
        )
        key = (width, height, cue.duration_frames)
        if key not in self._checked:
            result = check_custom_vfx(self._render, layer, ctx, self._params)
            self._checked.add(key)
            return result
        return render_custom_frame(self._render, layer, ctx, self._params)

    def _cue(self, name, start, count, role, **details):
        return _PythonCue(
            name=name,
            start_frame=start,
            duration_frames=count,
            python_id=self._id,
            source_sha256=self._digest,
            role=role,
            params=self._params.model_dump(mode="json"),
            **details,
        )

    def apply(self, layer, frame: int, *, name: str, start_frame: int, frame_count: int):
        """Process normalized premultiplied RGBA, bypassing frames outside the half-open window."""
        cue = self._cue(name, start_frame, frame_count, "shot")
        if type(frame) is not int or frame < 0:
            raise ValueError("Expected a nonnegative output frame.")
        if not start_frame <= frame < start_frame + frame_count:
            return layer
        result = self._apply(layer, frame, cue)
        self._recorder._record(cue)
        return result

    def transition(
        self,
        step: Transition,
        window: TransitionWindow,
        frame: int,
        read_layer,
        *,
        name: str,
        role: Literal["outgoing", "incoming", "post"] = "post",
        matte=None,
    ):
        """Render one active RGB transition frame, treating one source or the composite.

        Args:
            read_layer: Return normalized premultiplied RGBA by clip index and source position.
            role: Process one input before its native stack or the output after native post.
        """
        from clipflow.picture.rendering.compositor import render_transition_frame

        if role not in ("outgoing", "incoming", "post"):
            raise ValueError("Choose outgoing, incoming or post.")
        cue = self._cue(
            name,
            window.start,
            step.duration_frames,
            role,
            transition=step.model_dump(mode="json", exclude_none=True),
            window=asdict(window),
        )
        applied = False

        def read(index, position):
            nonlocal applied
            layer = read_layer(index, position)
            side = "outgoing" if index == step.after_clip else "incoming"
            if side == role:
                applied = True
                return self._apply(layer, frame, cue)
            return layer

        result = render_transition_frame(step, window, frame, read, matte=matte)
        if role == "post":
            result = self._apply(result, frame, cue)
            applied = True
        if applied:
            self._recorder._record(cue)
        return result
