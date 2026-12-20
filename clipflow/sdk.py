"""Record custom Python edits and effect ranges for later reuse."""

from dataclasses import asdict
from math import isfinite
from pathlib import Path
from typing import Literal

from clipflow.application.editing.custom_vfx_library import CustomVFXLibrary as CustomVFXLibrary
from clipflow.application.mcp import edit_sources, review_memory
from clipflow.application.mcp.python_vfx import prepare_python_trial as prepare_python_trial
from clipflow.application.mcp.python_vfx import trusted_source
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.custom_vfx import VFXContext, VFXParams
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.transition import Transition, TransitionWindow
from clipflow.rendering.custom_vfx import check_custom_vfx as check_custom_vfx
from clipflow.rendering.custom_vfx import render_custom_frame


class EditSources:
    """Snapshot the entry script and named helpers before rendering.

    :param workspace: Root also used by the ClipFlow MCP server.
    :param script: Entry script relative to the workspace or an absolute path inside it.
    :param fps: Output frames per second.
    """

    @staticmethod
    def script_directory(workspace, edit: str) -> Path:
        """Create the conventional working directory for a named edit."""
        ws = Workspace(Path(workspace))
        if not edit.strip() or edit in (".", "..") or any(c in edit for c in "/\\:"):
            raise ValueError("Expected a single edit folder name.")
        path = ws.root / "output" / edit / "scripts"
        if ws.contained(path) != path or path.resolve() != path:
            raise ValueError("Redirected script directory.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def __init__(self, workspace, script, *, fps, helpers=()):
        self.workspace = Workspace(Path(workspace))
        if type(fps) not in (int, float) or not isfinite(fps) or fps <= 0:
            raise ValueError("Specify the output fps.")
        self.fps = fps
        self.files = edit_sources.snapshot_scripts(self.workspace, [str(script), *map(str, helpers)])
        self.cues = {}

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
        from clipflow.rendering.stack_cpu import render_stack

        local = frame - start_frame
        if not 0 <= local < frame_count:
            raise ValueError("Frame outside the effect interval.")
        result = render_stack(layer, stack, local, frame_count=frame_count)
        self.track(name, start_frame, frame_count, stack)
        return result

    def finish(self, video, *, run=None):
        """Bind a closed video and optionally queue full review with a ClipFlow turn key."""
        ws = self.workspace
        path = ws.video(str(video), allow_generated=True)
        name = path.relative_to(ws.root).as_posix()
        manifest = edit_sources.bind(
            ws, name, review_memory._digest(path), self.files, self.fps, self.cues.values()
        )
        result = dict(video=name, manifest=manifest)
        if run is not None:
            from clipflow.application.mcp import edit_workflow

            key = edit_workflow.Control(op="status", run=run).run
            result["review_workflow"] = edit_workflow.register_render(ws, key, name)
        return result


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
        maps=None,
    ):
        """Render one active RGB transition frame, treating one source or the composite.

        :param read_layer: Return normalized premultiplied RGBA by clip index and source position.
        :param role: Process one input before its native stack or the output after native post.
        """
        from clipflow.rendering.compositor import render_transition_frame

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

        result = render_transition_frame(step, window, frame, read, matte=matte, maps=maps)
        if role == "post":
            result = self._apply(result, frame, cue)
            applied = True
        if applied:
            self._recorder._record(cue)
        return result
