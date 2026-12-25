"""Plan a cut and check its trials."""

from typing import Literal

import anyio
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.agent.mcp.replies import agent_words, compact_report, shot_table, with_sheets
from clipflow.editing.dialogue.voice_selection import LINE_FORMAT


class TrialTiming(BaseModel):
    """Optional placement controls for one trial on the original song clock."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    lines: list[dict] | None = Field(default=None, description=LINE_FORMAT)
    trims: list[list[float] | None] | None = None
    holds: list[float | None] | None = None
    own_lines: bool = False
    events: list[dict] | None = None
    speeds: list[float | None] | None = None
    include_words: bool = False
    auto_shift: bool = False
    cut_times: list[float | None] | None = None
    ramps: list[dict] | None = None
    retiming: list[dict] | None = None


def chapter_source(chapter):
    """Accept source_start and source_end, as clips spell them, in place of a chapter's source pair.

    Raises:
        ValueError: If a field that every chapter needs is absent.
    """
    chapter = dict(chapter)
    if "source" not in chapter and {"source_start", "source_end"} <= chapter.keys():
        chapter["source"] = [chapter.pop("source_start"), chapter.pop("source_end")]
    if missing := [name for name in ("music_start", "duration", "source") if name not in chapter]:
        raise ValueError(f"Each chapter needs music_start, duration and source [start, end]. Missing: {', '.join(missing)}.")
    return chapter


def register_cut(server, jobs, local):
    """Bind the tools that plan a cut and check its trials."""
    @server.tool(structured_output=False, annotations=local)
    async def plan_cut(
        video: str, audio: str, brief: str, chapters: list[dict], why: str = "",
        trial_chapter: StrictInt | None = None, previous: list[str] | None = None,
        timing: dict | None = None, trial_view: Literal["full", "table", "first"] = "full",
    ):
        """After inspect_music give chapters with music_start, duration, source bounds, story and moments
        (shot, saw, role). Give why for a partial song. Use zero-based trial_chapter and previous trial paths.
        trial_view=table compacts rows. first adds the opening check_cut view. Answer each clip via check_cut.
        Timing accepts events, lines, speeds, retiming and own_lines (true/false). Hits suggest timing, cut_times fixes it.
        """
        if trial_chapter is not None and not 0 <= trial_chapter < len(chapters):
            raise ValueError("Invalid chapter index")
        if trial_view != "full" and trial_chapter is None:
            raise ValueError("trial_view requires trial_chapter")
        if trial_chapter is None and (previous is not None or timing is not None):
            if len(chapters) != 1:
                raise ValueError("previous and timing require trial_chapter")
            trial_chapter = 0  # Four edits timed their only chapter without naming it.
        chapters = [chapter_source(chapter) for chapter in chapters]
        options = TrialTiming.model_validate(timing or {}).model_dump(exclude_unset=True)
        story = await anyio.to_thread.run_sync(jobs.plan_song, video, audio, brief, chapters, why)
        if trial_chapter is None or story["status"] != "ok":
            return agent_words(story)
        chapter = story["chapters"][trial_chapter]
        trial = await anyio.to_thread.run_sync(
            lambda: jobs.try_cut(video, None, None, audio, chapter["music_start"], chapter["duration"],
                                 previous=previous, **options)
        )
        report = agent_words(trial)
        if trial_view != "full":
            for key in ("clips", "cut_report"):
                rows = report.get(key)
                if rows and all(isinstance(row, dict) and "extras" not in row for row in rows):
                    table = shot_table({"shots": rows})
                    report[key + "_columns"] = table["shot_columns"]
                    report[key] = table["shots"]
        parts = with_sheets(report, "cut")
        if trial_view == "first" and report.get("status") == "ok" and report.get("plan"):
            first = await check_cut(report["plan"])
            if isinstance(first, list):
                parts.extend(first)
            else:
                from mcp.types import TextContent

                parts.append(TextContent(type="text", text=compact_report(first)))
        return parts

    @server.tool(structured_output=False, annotations=local)
    async def check_cut(plan: str, answer: dict | list[dict] | None = None):
        """Review a trial. Omit answer first. Lists work."""
        result = agent_words(await anyio.to_thread.run_sync(jobs.check_cut, plan, answer))
        if result.get("sheets"):
            return with_sheets(result, "check", "START, MIDDLE and END")
        return result
