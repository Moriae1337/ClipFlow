"""Decide the format of an edit. The user's words win, then the format picked in ClipFlow Live, then the footage."""

import json
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Optional, Union

from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.workspace import Workspace
from clipflow.live import edit_format
from clipflow.live.journal import project_folder
from clipflow.picture.rendering.animation_video import probe_stream, shown_size
from clipflow.setup import settings

_PROBED = 8  # Files with the most screen time that decide the footage's format.


def _chosen(key: str) -> Optional[str]:
    """Read the saved choice now, so a running agent follows a change without a restart."""
    return settings.chosen(key, settings.current(key)) or None


def edit_cycles(default: int) -> int:
    """How many improvement cycles follow a draft when the agent names no number."""
    chosen = _chosen("CLIPFLOW_EDIT_CYCLES")
    return default if chosen is None else int(chosen)


def summary() -> dict[str, int]:
    """The user's choices for the agent, or an empty dict when Settings holds none."""
    found = {}
    for key, name in (("CLIPFLOW_VIDEO_CRF", "crf"), ("CLIPFLOW_EDIT_CYCLES", "max_iterations")):
        if (value := _chosen(key)) is not None:
            found[name] = int(value)
    return found


def footage_format(workspace: Workspace, clips: list[dict]) -> dict[str, int]:
    """Use the dominant footage format and the saved defaults for new edits.

    Args:
        clips: Timeline clips as plan JSON.

    Returns:
        `width`, `height` and `fps`, or an empty dict when no file can be read.
    """
    seconds: dict[str, float] = {}
    for clip in clips:
        path = clip["asset_path"]
        seconds[path] = seconds.get(path, 0) + clip["timeline_end"] - clip["timeline_start"]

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


def draft_format(workspace: Workspace, plans: list[Path]) -> dict[str, int]:
    """Size and rate of a trial preview; empty for the built-in ones, so receipts of such drafts stay valid."""
    clips = [clip for path in plans for clip in json.loads(path.read_text(encoding="utf8")).get("clips", [])]
    found = footage_format(workspace, clips)
    folder = project_folder(workspace.root, dict(clips=clips))
    size, rate = edit_format.chosen(folder), edit_format.chosen_rate(folder)
    if found and size and edit_format.same_shape(size, (found["width"], found["height"])):
        found.update(width=size[0], height=size[1])
    if found and rate:
        found["fps"] = rate
    fields = ProjectPlan.model_fields
    return found if any(value != fields[name].default for name, value in found.items()) else {}


def fill_project(workspace: Workspace, plan) -> tuple:
    """Fill the format an inline project omits and apply the format picked in ClipFlow Live.

    Args:
        plan: A `ProjectPlan`, its JSON object or a workspace path.

    Returns:
        The plan, copied when changed, and what the agent should know about the change.
    """
    if plan is None:
        return plan, {}
    notes = {}
    if not isinstance(plan, str):
        plan, notes = _fill(workspace, plan)
    return _apply_pick(workspace, plan, notes)


def _fill(workspace: Workspace, plan: Union[dict, ProjectPlan]) -> tuple:
    given = set(plan if isinstance(plan, dict) else plan.model_fields_set)
    if {"width", "height"} & given:  # Half a frame size from the footage would change the shape.
        given |= {"width", "height"}
    used: dict = {}
    notes: dict = {}
    if {"width", "fps"} - given:
        try:
            edit = ProjectPlan.model_validate(plan).edit
        except ValueError:
            return plan, {}  # The preflight explains what is wrong with the plan.
        found = footage_format(workspace, [clip.model_dump() for clip in edit.clips])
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
    if not used:
        return plan, {}
    return (dict(plan, **used) if isinstance(plan, dict) else plan.model_copy(update=used)), notes


def _apply_pick(workspace: Workspace, plan, notes: dict) -> tuple:
    project = _read(workspace, plan)
    if project is None:
        return plan, notes
    folder = project_folder(workspace.root, project.model_dump(mode="json")["edit"])
    return _convert(workspace, plan, project, edit_format.chosen(folder), edit_format.chosen_rate(folder), notes)


def _read(workspace: Workspace, plan) -> Optional[ProjectPlan]:
    """Read a plan in any form, or return None for one that the preflight will refuse."""
    from clipflow.editing.project.project_render import load_project_plan

    try:
        return load_project_plan(workspace, plan) if isinstance(plan, str) else ProjectPlan.model_validate(plan)
    except (OSError, ValueError):
        return None


def _convert(workspace: Workspace, plan, project: ProjectPlan, size, rate: Optional[int], notes: dict) -> tuple:
    """Move a project to the user's size and rate where nothing has to be rebuilt; otherwise say what does."""
    made, texts, old = project, [], (project.width, project.height)
    choice: dict[str, int] = {}
    if size and size != old:
        choice.update(width=size[0], height=size[1])
        now = edit_format.text(old)
        texts.append(f"The user chose {edit_format.text(size)}.")
        if not edit_format.same_shape(size, old):
            texts.append(f"This plan is still {now}. {edit_format.REFRAME}")
        elif project.layers or project.animation:
            texts.append(f"This plan is still {now}, because its layers and masks fit only that size: "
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
        return plan, notes
    texts.append("If the user has named another format in the chat since then, add user_size=[width, height] or "
                 "user_fps to the export_edit options.")
    return plan if made is project else made, dict(notes, format_choice=dict(choice, note=" ".join(texts)))


def _change_rate(workspace: Workspace, project: ProjectPlan, rate: int) -> ProjectPlan:
    """Change the rate only when the result passes the same check as a render."""
    from clipflow.editing.project.project_render import render_project
    from clipflow.editing.project.project_revision import change_rate

    made = change_rate(project, rate)
    render_project(workspace, made)
    return made


def user_format(workspace: Workspace, plan, size, rate) -> tuple:
    """Apply a format the user named in the chat and keep it instead of the one picked in ClipFlow Live.

    Args:
        size: [width, height] or None.
        rate: Frames per second or None.

    Returns:
        The same as `fill_project`.
    """
    size, rate = size and edit_format.check(size), rate and edit_format.check_rate(rate)
    project = _read(workspace, plan)
    if project is None:
        raise ValueError("Use user_size and user_fps with a valid project plan or its saved path")
    edit_format.record(project_folder(workspace.root, project.model_dump(mode="json")["edit"]), size, rate)
    return _convert(workspace, plan, project, size, rate, {})


def output_range(notes: dict, start: int, end: Optional[int]) -> tuple:
    """Move a frame range given for the plan's former rate to the new one."""
    choice = notes.get("format_choice", {})
    if "was_fps" not in choice:
        return start, end
    ratio = choice["fps"] / choice["was_fps"]
    return round(start * ratio), end if end is None else max(round(end * ratio), round(start * ratio) + 1)
