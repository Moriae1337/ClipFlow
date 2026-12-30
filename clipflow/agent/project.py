"""Revise, preflight, render and deliver scripted projects using the user's Live preferences."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from clipflow.core.contracts.plan import TimelineClip
from clipflow.core.contracts.project import ProjectPlan, ReviewPolicy
from clipflow.core.contracts.sound.audio_timeline import AudioLock
from clipflow.core.files import digest_json, source_signature
from clipflow.core.plans import load_project_plan
from clipflow.core.workspace import Workspace
from clipflow.live.edits import edit_format
from clipflow.live.review.journal import project_folder
from clipflow.picture.rendering.stream_info import probe_stream, shown_size
from clipflow.setup import settings

_PROBED = 8  # Files with the most screen time that decide the footage's format.


def _dialogue_revision(workspace: Workspace, plan: Path) -> str:
    """Fingerprint the dialogue plan, sidecars and referenced media before and after revision."""
    from clipflow.editing.dialogue import speech_review

    media: set[str] = set()
    data = plan.read_bytes()
    files: list = [(str(plan), hashlib.sha256(data).hexdigest())]
    for suffix in (speech_review.VOICES, speech_review.CHECK):
        path = speech_review.cut_artifact(plan, suffix)
        files.append(hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None)
    edit = json.loads(data)
    if edit.get("music_path"):
        media.add(edit["music_path"])
    for track in ("clips", "dialogue_overlays"):
        media.update(item["asset_path"] for item in edit.get(track, []) if item.get("asset_path"))
    for name in sorted(media):
        source = workspace.contained(workspace.root / name)
        files.append((name, source_signature(source) if source.is_file() else None))
    return digest_json(files)


def revise_dialogue(workspace: Workspace, plan: str, lines: list, catalog_path: str | None = None,
                    include_words: bool = False) -> dict:
    """Replace dialogue for a saved `.edit_plan.json` without changing the original picture or timing."""
    from clipflow.editing.dialogue import line_revision

    parent = workspace.contained(workspace.root / plan)
    if not parent.is_file() or not parent.name.endswith(".edit_plan.json"):
        raise ValueError(f"plan must be a saved .edit_plan.json path: {plan}")
    revision = _dialogue_revision(workspace, parent)
    catalog = workspace.catalog(catalog_path)
    directory = workspace.create_run("cut-" + uuid4().hex)
    result = line_revision.revise_dialogue(parent, directory / "cut.edit_plan.json", lines, catalog, include_words)
    if revision != _dialogue_revision(workspace, parent):
        raise ValueError("Chapter changed during dialogue revision. Review the current plan.")
    return result


def _chosen(key: str) -> Optional[str]:
    """Read the saved choice now, so a running agent follows a change without a restart."""
    return settings.chosen(key, settings.current(key)) or None


def summary() -> dict[str, int]:
    """Return the saved encoding quality when set."""
    value = _chosen("CLIPFLOW_VIDEO_CRF")
    return {} if value is None else {"crf": int(value)}


def footage_format(workspace: Workspace, clips: list[TimelineClip]) -> dict[str, int]:
    """Use the dominant footage format and the saved defaults for new edits.

    Returns:
        `width`, `height` and `fps`, or an empty dict when no file can be read.
    """
    seconds: dict[str, float] = {}
    for clip in clips:
        path = clip.asset_path
        seconds[path] = seconds.get(path, 0) + clip.timeline_end - clip.timeline_start

    def read(path):
        try:
            stream = probe_stream(workspace.video(path, allow_generated=True))
            size = edit_format.fit(shown_size(stream), settings.FULL_HD, enlarge=False)
            return *size, min(settings.AUTO_FPS, max(1, round(Fraction(stream["avg_frame_rate"]))))
        except Exception:  # An unreadable file is reported by the render itself.
            return None

    longest = sorted(seconds, key=seconds.__getitem__, reverse=True)[:_PROBED]
    shares: dict[tuple, float] = {}
    with ThreadPoolExecutor(4) as pool:
        for path, found in zip(longest, pool.map(read, longest)):
            if found:
                shares[found] = shares.get(found, 0) + seconds[path]
    if not shares:
        return {}
    largest: tuple = max(shares, key=shares.__getitem__)
    width, height, fps = largest
    if resolution := _chosen("CLIPFLOW_RESOLUTION"):
        width, height = edit_format.fit((width, height), settings.resolution_box(int(resolution)))
    return dict(width=width, height=height, fps=int(_chosen("CLIPFLOW_FPS") or fps))


def fill_project(workspace: Workspace, plan: ProjectPlan | dict | str, *,
                 user_size: tuple[int, int] | list[int] | None = None, user_fps: int | None = None,
                 adjustments: list[dict] | None = None, clip_updates: list[dict] | None = None) -> tuple[ProjectPlan, dict]:
    """Apply revisions before changing the plan's clock to the user's chosen rate."""
    if isinstance(plan, str):
        project, notes = load_project_plan(workspace, plan), {}
        if adjustments is not None:
            project = ProjectPlan.model_validate(dict(project.model_dump(mode="json"), adjustments=adjustments))
    else:
        if adjustments is not None:
            raise ValueError("Use adjustments with a saved project path")
        project, notes = _fill(workspace, ProjectPlan.model_validate(plan))
    if clip_updates is not None:
        from clipflow.editing.project.project_revision import revise_clips

        project = revise_clips(project, clip_updates)
    folder = project_folder(workspace.root, project.edit.model_dump(mode="json"))
    size = edit_format.check(user_size) if user_size is not None else None
    rate = edit_format.check_rate(user_fps) if user_fps is not None else None
    if size or rate:
        edit_format.record(folder, size, rate)
    return _convert(workspace, project, size or edit_format.chosen(folder), rate or edit_format.chosen_rate(folder), notes)


def _fill(workspace: Workspace, plan: ProjectPlan) -> tuple[ProjectPlan, dict]:
    """Use saved settings and the footage only for omitted fields of inline plans."""
    given = set(plan.model_fields_set)
    if {"width", "height"} & given:  # Half a frame size from the footage would change the shape.
        given |= {"width", "height"}
    used: dict = {}
    notes: dict = {}
    if {"width", "fps"} - given:
        edit = plan.edit
        found = footage_format(workspace, edit.clips)
        if edit.transition_fps:  # Transitions are timed in frames of their own rate.
            found["fps"] = edit.transition_fps
        used = {name: value for name, value in found.items() if name not in given}
    if used:
        text = "Using the saved defaults or footage for omitted fields. Set a field in the plan to override it."
        if "fps" in used:
            text += f" Frame numbers in the plan count at {used['fps']} fps."
        notes["footage_format"] = dict(used, note=text)
    if "crf" not in given and (crf := _chosen("CLIPFLOW_VIDEO_CRF")):
        used["crf"] = int(crf)
        notes["user_defaults"] = dict(crf=int(crf), note="Taken from the user's Settings because the plan omits it.")
    return plan.model_copy(update=used) if used else plan, notes


def _convert(workspace: Workspace, project: ProjectPlan, size, rate: Optional[int], notes: dict) -> tuple:
    """Apply the user's size and rate when possible and explain any required rebuilds."""
    made, texts, old = project, [], (project.width, project.height)
    choice: dict[str, int] = {}
    if size and size != old:
        choice.update(width=size[0], height=size[1])
        now = edit_format.text(old)
        texts.append(f"The user chose {edit_format.text(size)}.")
        if not edit_format.same_shape(size, old):
            texts.append(f"This plan is still {now}. {edit_format.REFRAME}")
        elif project.animation:
            texts.append(f"This plan is still {now}, because its animations fit only that size: "
                         "render them again, then set the project's width and height.")
        else:
            made = made.model_copy(update=dict(width=size[0], height=size[1]))
            texts.append(f"It replaces {now}. Check titles made for the old size.")
    if rate and rate != project.fps:
        choice["fps"] = rate
        texts.append(f"The user chose {rate} fps.")
        try:
            made = _change_rate(workspace, made, rate)
            choice["was_fps"] = project.fps
            texts.append(f"It replaces {project.fps} fps: effects, transitions and markers keep their moments, and frame "
                         f"numbers now count at {rate} fps. Footage and videos rendered earlier only repeat or drop "
                         "frames, so render your own animations again at the new rate.")
        except ValueError as error:
            texts.append(f"This plan stays at {project.fps} fps: {str(error)[:300]}. Rebuild that part, then set fps and "
                         "move every frame number with it.")
    if not choice:
        return project, notes
    return made, dict(notes, format_choice=dict(choice, note=" ".join(texts)))


def _change_rate(workspace: Workspace, project: ProjectPlan, rate: int) -> ProjectPlan:
    """Change the rate only when the result passes the same check as a render."""
    from clipflow.editing.project.project_render import render_project
    from clipflow.editing.project.project_revision import change_rate

    made = change_rate(project, rate)
    render_project(workspace, made)
    return made


def output_range(notes: dict, start: int, end: Optional[int]) -> tuple:
    """Move a frame range given for the plan's former rate to the new one."""
    choice = notes.get("format_choice", {})
    if "was_fps" not in choice:
        return start, end
    ratio = choice["fps"] / choice["was_fps"]
    return round(start * ratio), end if end is None else max(round(end * ratio), round(start * ratio) + 1)


def render_project(workspace: Workspace, plan: ProjectPlan | dict | str, *, render: bool = False,
                   start: int = 0, end: int | None = None, reuse: bool = True, save_plan: bool = False,
                   user_size: tuple[int, int] | list[int] | None = None, user_fps: int | None = None,
                   adjustments: list[dict] | None = None, clip_updates: list[dict] | None = None,
                   qa_policy: ReviewPolicy | dict | None = None, audio_lock: AudioLock | dict | None = None) -> dict:
    """Preflight a plan or workspace JSON path and optionally render a fresh revision.

    The range is in output frames at the original plan's rate, with an exclusive end.
    Pass the mixer's `audio_lock` to pin the audio. Use `save_plan` to keep a preflight snapshot.
    Live publication is a separate step.
    """
    from clipflow.editing.project import project_render, project_revision

    if any(type(flag) is not bool for flag in (render, reuse, save_plan)):
        raise ValueError("render, reuse and save_plan must be booleans")
    if type(start) is not int or start < 0 or end is not None and (type(end) is not int or end <= start):
        raise ValueError("Use a nonempty range of whole frames starting at zero or later")
    if save_plan and isinstance(plan, str) and adjustments is None and clip_updates is None:
        raise ValueError("Use save_plan with an inline plan or a revision")
    lock = AudioLock.model_validate(audio_lock) if audio_lock is not None else None
    policy = ReviewPolicy.model_validate(qa_policy) if qa_policy is not None else None
    project, notes = fill_project(workspace, plan, user_size=user_size, user_fps=user_fps,
                                  adjustments=adjustments, clip_updates=clip_updates)
    start, end = output_range(notes, start, end)
    report = project_render.render_project(workspace, project, render, start, end, reuse, policy, lock)
    if save_plan and not render:
        if lock is not None:
            project = project.model_copy(update={"audio_lock": lock})
        report["plan"] = project_revision.save_preflight(workspace, project)
    return report | notes


def deliver(workspace: Workspace, video: str, filename: str, *, folder: Literal["output/final", "."] = "output/final",
            clean: bool = False) -> dict:
    """Copy a finished MP4 without overwriting files, optionally clearing unused older previews."""
    from clipflow.editing.project import delivery

    if type(clean) is not bool:
        raise ValueError("clean must be a boolean")
    result = delivery.copy_mp4(workspace, video, filename, folder)
    if clean:
        from clipflow.live.edits.project_files import remove_old_previews

        try:
            result["cleaned"] = remove_old_previews(workspace.root, keep=video)
        except Exception as error:
            result["cleaned"] = {"error": str(error)}
    return result
