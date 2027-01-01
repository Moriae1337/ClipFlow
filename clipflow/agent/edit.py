"""Render Python edits and place overlays in them."""

from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from math import isfinite
from pathlib import Path
from typing import Any, cast, get_args

import numpy as np

from clipflow.agent.live_launch import open_for_render
from clipflow.agent.project import require_live_format, saved_quality
from clipflow.core.workspace import Workspace
from clipflow.editing.script_render import Span, render_script
from clipflow.live.edits import edit_format, projects, versions
from clipflow.live.review import journal
from clipflow.setup import settings


def open_workspace(root: str | Path = ".") -> Workspace:
    """Open a project with installed paths and any environment overrides."""
    settings.apply()
    return Workspace(Path(root))


def mask_frames(workspace: Workspace, mask_id: str, frames: Iterable[int] | None = None) -> Iterator[np.ndarray]:
    """Stream all saved masks or selected absolute frame numbers in request order."""
    from clipflow.picture.segmentation.layer_masks import registry

    store = registry(workspace)
    return store.iter_frames(store.resolve(mask_id), frames)


class Edit:
    """Render the frame function of a saved script in one project.

    Args:
        workspace: Project root shared with MCP. Defaults to the current folder.
        fps: Script timeline rate. Live can override the encoded rate without changing script time.
    """

    def __init__(self, workspace: str | Path = ".", *, fps: float) -> None:
        self.workspace = open_workspace(workspace)
        if type(fps) not in (int, float) or not isfinite(fps) or fps <= 0:
            raise ValueError("Specify the output fps.")
        self.fps = fps

    def render_live(self, draw: Callable[[int], np.ndarray], frames: int, *, why: str, title: str | None = None,
                    audio: str | Path | None = None, cuts: Iterable[int] = (), together: Iterable[Span] = (),
                    workers: int | None = None, crf: int | None = None) -> dict:
        """Publish a full preview directly to Live without retaining a second video or part cache.

        Args:
            why: Explain the change and its timing for this version.
            title: Start a new edit when supplied. Omit to add a version to the current edit.

        Returns:
            The render report with the registered Live path in video.
        """
        ws = self.workspace
        folder = ws.direct(ws.root / "output/live")
        if title is not None:
            if not title.strip() or len(title) > 70:
                raise ValueError("Use a title of 1 to 70 characters.")
            versions.history(folder)

        def render_preview(staged: Path) -> dict:
            report = self.render(draw, frames, staged.relative_to(ws.root), audio=audio, cuts=cuts,
                                 together=together, workers=workers, crf=crf, keep_parts=False)
            require_live_format(folder, staged)
            return report

        previous = versions.revisions(folder) if title is not None and folder.is_dir() else {}
        result = versions.render_snapshot(folder, render_preview, why)
        if title is not None:
            projects.announce(folder, title, previous=previous)
        open_for_render(folder, ws.root)
        return result | dict(video=result["video"].relative_to(ws.root).as_posix())

    def render(self, draw: Callable[[int], np.ndarray], frames: int, output: str | Path, *,
               audio: str | Path | None = None, cuts: Iterable[int] = (), together: Iterable[Span] = (),
               changed: Iterable[Span] | None = None, base: str | Path | None = None,
               workers: int | None = None, crf: int | None = None, keep_parts: bool = True) -> dict:
        """Draw output frames, add sound and save the video.

        Args:
            draw: A top-level function of the saved script: `draw(frame_number)` returns a BGR uint8 image.
                Load pictures inside it through `functools.lru_cache`, since every process loads its own.
            output: Output path inside the workspace.
            cuts: First frames of new shots.
            together: `[start, end)` ranges whose frames use earlier frames of the same range.
            changed: `[start, end)` ranges to redraw in a new version; `[]` changes only the sound.
            base: The earlier video to keep the other frames from, `output` itself by default.
            workers: Number of processes, chosen by processor and memory when omitted.
            crf: H.264 quality, lower is better. The quality saved in Settings by default, otherwise 14.
            keep_parts: Set to False for a separate disposable preview that needs no revision cache.

        Returns:
            `frames`, `redrawn`, `workers`, `seconds` and `video`.
        """
        ws = self.workspace
        if crf is None:
            saved = saved_quality()
            crf = 14 if saved is None else saved
        with journal.script_activity(ws.root, "render", output) as progress:
            folder = journal.project_folder(ws.root, [str(output)])
            report = render_script(
                draw, frames, ws.direct(ws.root / output), fps=self.fps,
                output_size=edit_format.chosen(folder), output_fps=edit_format.chosen_rate(folder),
                audio=ws.contained(ws.root / str(audio)) if audio else None,
                cuts=cuts, together=together, changed=changed, base=versions.workspace_video(ws, str(base)) if base else None,
                workers=workers, crf=crf, progress=progress, keep_parts=keep_parts,
            )
            video = ws.video(str(output), allow_generated=True).relative_to(ws.root)
            return report | dict(video=video.as_posix())

    @contextmanager
    def overlay(
        self, path: str, start_frame: int, duration_frames: int, *, peak_frame: int | None = None,
        blend_mode: str = "normal", opacity: float = 0.5, source_start_seconds: float | None = None,
        change: Callable[[np.ndarray, int], np.ndarray] | None = None,
    ) -> Iterator[Callable[[np.ndarray, int], np.ndarray]]:
        """Yield a streaming overlay for increasing output frames in an OpenCV loop.

        Args:
            peak_frame: Absolute output accent. Explicit source seconds override automatic timing.
            change: Optional function of the overlay, fitted to the frame as premultiplied RGBA float32, and its
                local frame. It returns the changed layer, for example moved, scaled or blurred.

        Returns:
            A callable taking (BGR uint8 image, output frame) and returning a BGR image.
        """
        from clipflow.picture.overlays.blending import BlendMode, open_overlay
        from clipflow.picture.overlays.files import materialize

        if type(start_frame) is not int or start_frame < 0 or type(duration_frames) is not int or duration_frames < 1:
            raise ValueError("Use a nonnegative start frame and positive frame count.")
        if blend_mode not in get_args(BlendMode):
            raise ValueError("Choose blend_mode from " + ", ".join(get_args(BlendMode)) + ".")
        path = str(path)
        rate = Fraction(str(self.fps)).limit_denominator(1000000)
        process = shape = None
        previous = -1
        with ExitStack() as resources:
            def apply(bgr: np.ndarray, frame: int) -> np.ndarray:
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
                    file = materialize(self.workspace, path)
                    shape = bgr.shape
                    position, reader = open_overlay(
                        file, path, rate, shape[1], shape[0], start_frame, duration_frames, cast(BlendMode, blend_mode),
                        opacity=opacity, peak_frame=peak_frame, source_start=source_start_seconds, change=change,
                    )
                    process = resources.enter_context(reader)
                    cast(Any, apply).source_start_seconds = position
                if shape != bgr.shape:
                    raise ValueError("Keep the same frame dimensions throughout the overlay.")
                result = process(bgr[..., ::-1].astype(np.float32) / 255, local)
                previous = local
                return np.ascontiguousarray(np.rint(result[..., ::-1].clip(0, 1) * 255).astype(np.uint8))

            resources_closed = False
            try:
                yield apply
            finally:
                resources_closed = True
