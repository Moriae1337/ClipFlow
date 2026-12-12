from __future__ import annotations

import json
import math
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, Optional, Set, Union

from clipflow.application.editing.edit import catalog_edit
from clipflow.application.editing.job import _BudgetExhausted, _digest
from clipflow.application.editing.preflight import _check_interpretation
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.application.sources.descriptions import describe_source, has_ready_description
from clipflow.application.sources.indexing import index_source
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock
from clipflow.catalog.encoder import LocalTextEncoder
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS, DEFAULT_TARGET_THEME
from clipflow.planning.sequence_timing import CUT_MIN_HOLD_SECONDS

# Shots shorter than the shortest on-screen cut can never be used; every longer one is described and searched
# (was 0.8 s, the old assembler's hold, which hid 0.5-0.8 s fight shots from search).
MIN_HOLD_SECONDS = CUT_MIN_HOLD_SECONDS
# Larger batches halve per-request agent overhead; schema and recipe do not depend on batch size.
DESCRIPTION_BATCH_SIZE = 15


def description_sample_size(duration: float) -> int:
    """Scenes to describe for a target length; fast-cut sources need several candidates per second."""
    return min(400, max(30, math.ceil(duration * 3)))


# Retrieval matches only part of the chosen footage (about half on one test run).
SOURCE_COVERAGE_TARGET = 3.0


def source_coverage(shots, duration: float) -> Dict[str, Any]:
    """Return usable seconds of the given shots and their ratio to the clip duration.

    One frame is removed from each shot, as in the capacity preflight.
    """
    usable = sum(s["candidate"]["source_end"] - s["candidate"]["source_start"] - 1 / 30 for s in shots)
    return dict(usable_seconds=round(usable, 1), duration=duration, ratio=round(usable / duration, 2),
                target_ratio=SOURCE_COVERAGE_TARGET)


def generate_edit(
    video_path: Union[Path, str],
    audio_path: Union[Path, str],
    output_path: Union[Path, str],
    *,
    provider: Any,
    catalog_path: Union[Path, str],
    theme: str = DEFAULT_TARGET_THEME,
    duration: float = DEFAULT_EDIT_SECONDS,
    max_model_dispatches: int = 0,
    interpretation_path: Optional[Union[Path, str]] = None,
    render: bool = False,
    progress: Optional[Callable[[float, str], None]] = None,
    encoder: Optional[Any] = None,
    dialogue: bool = False,
    transcript_path: Optional[Union[Path, str]] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
    dialogue_retrieval: bool = False,
    voice_budget_seconds: Optional[float] = None,
    dialogue_keywords: Optional[Any] = None,
    scene_workers: int = 1,
    description_workers: int = 1,
    block_selection_path: Optional[Union[Path, str]] = None,
    music_start: Optional[float] = None,
    voice_story: Optional[Union[Path, str]] = None,
    known_talking: Optional[Callable[[], Set[str]]] = None,
    plan_attempts: Optional[int] = None,
    trust_outline: bool = False,
) -> Dict[str, Any]:
    """Prepare source evidence and build a catalog edit under one cumulative request limit.

    :param max_model_dispatches: Fresh requests across preparation and planning, including failed attempts and resumes.
    :param interpretation_path: Existing audio interpretation cache; no audio inference is started.
    :param block_selection_path: Ready block selection; only its shots are described and cut.
    :param music_start: Song second where the edit begins, e.g. a map-outline chapter's start.
    :param voice_story: A song chapter's ready ``stories.json``; its lines are cut without a new line search.
    :param known_talking: Returns shots other song chapters saw with a talking face.
    :param plan_attempts: Plans to try before a draft; an edit without voice repairs at most once.
    :param trust_outline: Use the outline's card-chosen shots without the image check or a model assembly choice.
    :returns: Catalog result with preparation included in dispatch counts.
    """
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
        or type(max_model_dispatches) is not int
        or max_model_dispatches < 0
        or not isinstance(theme, str)
        or not theme.strip()
    ):
        raise ValueError("Use positive duration, a nonempty brief and a nonnegative request budget")
    requested = [Path(p) for p in (video_path, audio_path, output_path, catalog_path)]
    if type(dialogue) is not bool or (transcript_path is not None and not dialogue):
        raise ValueError("A transcript requires explicit dialogue=True")
    if type(dialogue_retrieval) is not bool or (dialogue_retrieval and not dialogue):
        raise ValueError("Dialogue retrieval requires explicit dialogue=True")
    if (voice_budget_seconds is not None or dialogue_keywords is not None) and not dialogue_retrieval:
        raise ValueError("Voice budget and dialogue keywords require dialogue_retrieval=True")
    if voice_budget_seconds is not None and (
        type(voice_budget_seconds) not in (int, float)
        or not math.isfinite(voice_budget_seconds)
        or not 0 < voice_budget_seconds <= duration
    ):
        raise ValueError("Voice budget must be positive and not exceed clip duration")
    if type(description_workers) is not int or not 1 <= description_workers <= 8:
        raise ValueError("Description workers must be an integer from 1 to 8")
    if voice_story is not None and not dialogue:
        raise ValueError("A voice story requires explicit dialogue=True")
    check = check_cancelled or (lambda: None)
    if dialogue_retrieval:
        from clipflow.dialogue.retrieval.lexical import compile_keyword_query
        from clipflow.dialogue.retrieval.requests import validate_retrieval_constraints

        validate_retrieval_constraints(
            theme, duration, voice_budget_seconds if voice_budget_seconds is not None else duration
        )
        if dialogue_keywords is not None:
            compile_keyword_query(dialogue_keywords)
    check()
    if any(p.is_symlink() for p in requested):
        raise ValueError("Generation paths must not be symlinks")
    video, audio, output, database = [p.resolve() for p in requested]
    interpretation = Path(interpretation_path).resolve() if interpretation_path else None
    job = output.with_suffix(".catalog-job")
    inputs = [video, audio, database] + ([interpretation] if interpretation else [])
    destinations = [output, output.with_suffix(".edit_plan.json"), output.with_suffix(".timing.json"), job]
    if dialogue:
        destinations.append(output.with_suffix(".dialogue.json"))
    if transcript_path is not None:
        _digest_file(transcript_path)
        inputs.append(Path(transcript_path).resolve())
    if block_selection_path is not None:
        if Path(block_selection_path).is_symlink() or not Path(block_selection_path).is_file():
            raise ValueError("Block selection must be an existing regular JSON file")
        inputs.append(Path(block_selection_path).resolve())
    if (
        not video.is_file()
        or not audio.is_file()
        or output.suffix.lower() != ".mp4"
        or database.suffix.lower() not in (".sqlite", ".sqlite3", ".db")
        or database in (video, audio)
        or database.is_dir()
        or any(p in inputs or p.is_symlink() for p in destinations)
        or any(job in p.parents for p in inputs)
    ):
        raise ValueError("Use existing source media, a SQLite catalog and a separate MP4 output")
    if video.with_suffix(".edit_plan.json").is_file():
        raise ValueError("Refusing a generated preview as source; select original footage")
    if not (job / "state.json").exists() and any(p.exists() for p in destinations if p != job):
        raise ValueError("Refusing to overwrite existing output without a matching catalog job")
    if encoder is None:
        try:
            encoder = LocalTextEncoder()
            encoder.encode(["catalog readiness check"])
        except (ImportError, OSError, ValueError) as error:
            raise ValueError(
                "Catalog search needs a local semantic runtime and cached MiniLM weights; "
                "see README.md#local-search-setup. No model request was made."
            ) from error
    report = progress or (lambda percent, message: None)
    source_id, audio_id = fingerprint_source(video), fingerprint_source(audio)
    if interpretation:
        _check_interpretation(interpretation, audio, audio_id, duration)
    sample = description_sample_size(duration)
    chapters = min(8, max(1, math.ceil(duration / 10)))
    identity = dict(
        source_id=source_id,
        audio_id=audio_id,
        source=str(video),
        audio=str(audio),
        catalog=str(database),
        theme=theme.strip(),
        duration=duration,
        provider=provider.name,
        model=provider.model,
        sample=sample,
    )
    if dialogue:
        identity.update(
            dialogue=True, transcript_sha256=_digest_file(transcript_path) if transcript_path else None
        )
    if dialogue_retrieval:
        identity.update(
            dialogue_retrieval=True,
            voice_budget_seconds=voice_budget_seconds,
            dialogue_keywords=dialogue_keywords,
        )
    if block_selection_path is not None:
        # A resumed job must keep the same chosen blocks; unscoped identities stay unchanged.
        identity["block_selection_sha256"] = _digest(block_selection_path)
    if voice_story is not None:
        identity["voice_story_sha256"] = _digest(voice_story)
    job.mkdir(parents=True, exist_ok=True)
    preparation_path = job / "preparation.json"
    if preparation_path.is_symlink():
        raise ValueError("Preparation ledger must not be a symlink")
    with description_lock(preparation_path):
        if preparation_path.exists():
            preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
            if preparation["identity"] != identity:
                raise ValueError("Preparation identity changed; use a new output")
        else:
            preparation = dict(identity=identity, attempts=[])
            write_json_atomic(preparation_path, preparation, overwrite=False)
        before = len(preparation["attempts"])
        planning_attempts = 0
        planning_state = job / "state.json"
        if planning_state.is_symlink():
            raise ValueError("Job state must not be a symlink")
        if planning_state.exists():
            planning_attempts = len(json.loads(planning_state.read_text(encoding="utf-8"))["attempts"])

        preparation_gate = Lock()

        class PreparationProvider:
            name, model = provider.name, provider.model
            # Providers with mutable retry settings retain the serial retry boundary.
            supports_concurrent_requests = (
                getattr(provider, "supports_concurrent_requests", False) is True
                and getattr(provider, "attempts", None) is None
            )

            def generate(self, request):
                check()
                with preparation_gate:
                    if len(preparation["attempts"]) + planning_attempts >= max_model_dispatches:
                        raise _BudgetExhausted("Preparation request budget exhausted")
                    preparation["attempts"].append(request.response_schema.__name__)
                    write_json_atomic(preparation_path, preparation)
                if self.supports_concurrent_requests:
                    return provider.generate(request)
                attempts = getattr(provider, "attempts", None)
                if attempts is not None:
                    provider.attempts = 1
                try:
                    return provider.generate(request)
                finally:
                    if attempts is not None:
                        provider.attempts = attempts

        source_warning: Optional[Dict[str, Any]] = None
        try:
            report(5, "Loading source catalog")
            snapshot = None
            if database.is_file():
                with SourceCatalog(database) as catalog:
                    snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
            if snapshot is None and planning_state.exists():
                raise ValueError("Catalog analysis changed after planning began; use a new output")
            if snapshot is None:
                index_source(video, database)
                with SourceCatalog(database) as catalog:
                    snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
            if Path(snapshot["source_path"]).resolve() != video:
                raise ValueError(
                    "Catalog source path differs from selected video; reindex the selected source"
                )
            scope = None
            pool = snapshot["shots"]
            if block_selection_path is not None:
                from clipflow.application.editing.block_selection import selection_shot_ids

                # Same one-frame margin the capacity preflight removes from each shot.
                scope = selection_shot_ids(snapshot, block_selection_path, MIN_HOLD_SECONDS + 1 / 30)
                if not scope:
                    raise ValueError("Chosen blocks have no shot long enough to cut")
                pool = [s for s in snapshot["shots"] if s["shot_id"] in set(scope)]
                coverage = source_coverage(pool, duration)
                if coverage["ratio"] < 1:
                    raise ValueError(
                        f"Chosen blocks have {coverage['usable_seconds']} s of usable footage for a "
                        f"{duration} s edit; choose more blocks or a shorter duration"
                    )
                if coverage["ratio"] < SOURCE_COVERAGE_TARGET:
                    source_warning = dict(
                        coverage,
                        recommended_max_duration=math.floor(coverage["usable_seconds"] / SOURCE_COVERAGE_TARGET),
                        message=(
                            f"Chosen blocks have {coverage['usable_seconds']} s of usable footage for a "
                            f"{duration} s edit ({coverage['ratio']}x, recommended {SOURCE_COVERAGE_TARGET:g}x). "
                            "Planning may stop for lack of distinct shots; choose more blocks or a shorter duration."
                        ),
                    )
                    report(12, source_warning["message"])
            with SourceCatalog(database) as catalog:
                ready = sum(has_ready_description(catalog, shot, database.parent) for shot in pool)
                declared_ready = sum(
                    any(r["status"] == "ready" for r in catalog.descriptions_for(shot["shot_id"]))
                    for shot in pool
                )
            if planning_state.exists() and ready != declared_ready:
                raise ValueError(
                    "Catalog evidence changed after planning began; repair it separately or use a new output"
                )
            needed = min(sample, len(pool)) if scope is None else len(pool)
            if not planning_state.exists() and ready < needed:
                report(15, "Preparing reusable scene descriptions")
                selection = (
                    # Same one-frame margin the capacity preflight removes from each shot.
                    dict(limit=sample, min_shot_seconds=MIN_HOLD_SECONDS + 1 / 30)
                    if scope is None
                    else dict(selected_shot_ids=scope)
                )
                describe_source(
                    video, database, PreparationProvider(), reuse_ready=True,
                    workers=description_workers, batch_size=DESCRIPTION_BATCH_SIZE, **selection,
                )
        except _BudgetExhausted:
            exhausted: Dict[str, Any] = dict(
                status="budget_exhausted",
                stage="preparation",
                job=str(job),
                model_dispatches=len(preparation["attempts"]) + planning_attempts,
                new_model_dispatches=len(preparation["attempts"]) - before,
            )
            if source_warning is not None:
                exhausted["source_warning"] = source_warning
            return exhausted
        report(35, "Planning verified catalog scenes and music timing")
        operation: Callable = catalog_edit
        extra: Dict[str, Any] = dict(chapter_count=chapters)
        if known_talking is not None:
            extra["known_talking"] = known_talking
        if plan_attempts is not None:
            extra["max_outline_repairs"] = min(plan_attempts - 1, 1)
        if trust_outline:
            extra["trust_outline"] = True
        if scope is not None:
            extra["shot_scope"] = scope
        if music_start is not None:
            extra["music_start"] = music_start
        if dialogue:
            from clipflow.application.editing.dialogue_generation import generate_dialogue_edit

            operation = generate_dialogue_edit
            extra = dict(transcript_path=transcript_path, check_cancelled=check, chapter_count=chapters)
            if known_talking is not None:
                extra["known_talking"] = known_talking
            if plan_attempts is not None:
                extra["plan_attempts"] = plan_attempts
            if trust_outline:
                extra["trust_outline"] = True
            # A song chapter keeps its window, its blocks and the song's chosen lines.
            for key, value in (("shot_scope", scope), ("music_start", music_start), ("voice_story", voice_story)):
                if value is not None:
                    extra[key] = value
            if dialogue_retrieval:
                extra.update(
                    dialogue_retrieval=True,
                    voice_budget_seconds=voice_budget_seconds,
                    dialogue_keywords=dialogue_keywords,
                )
        result = operation(
            video,
            audio,
            output,
            catalog_path=database,
            theme=theme,
            provider=provider,
            duration=duration,
            max_model_dispatches=max(0, max_model_dispatches - len(preparation["attempts"])),
            interpretation_path=interpretation,
            render=render,
            encoder=encoder,
            scene_workers=scene_workers,
            **extra,
        )
        if dialogue and result["status"] == "no_usable_voice":
            # Survey 2026-11-29: 3 jobs ended with no voice and no edit; the same footage still cuts to the music.
            report(60, "No usable dialogue; editing to the music alone")
            spent = len(preparation["attempts"]) + result["model_dispatches"]
            music_only = catalog_edit(
                video, audio, output.with_name(output.stem + ".music-only.mp4"),
                catalog_path=database, theme=theme, provider=provider, duration=duration,
                max_model_dispatches=max(0, max_model_dispatches - spent),
                interpretation_path=interpretation, render=render, encoder=encoder,
                scene_workers=scene_workers, chapter_count=chapters,
                **{k: v for k, v in (("shot_scope", scope), ("music_start", music_start),
                                     ("known_talking", known_talking)) if v is not None},
                **({"max_outline_repairs": min(plan_attempts - 1, 1)} if plan_attempts is not None else {}),
                **({"trust_outline": True} if trust_outline else {}),
            )
            if music_only["status"] in ("planned", "rendered"):
                music_only["status"] = "draft_needs_review"  # The user asked for dialogue and got none.
            music_only["music_only"] = dict(
                reason=f"No dialogue line was usable ({result['stage']}); this edit plays the music alone.",
                dialogue=result,
            )
            for key in ("model_dispatches", "new_model_dispatches"):
                music_only[key] += result[key]
            result = music_only
        result["model_dispatches"] += len(preparation["attempts"])
        result["new_model_dispatches"] += len(preparation["attempts"]) - before
        if source_warning is not None:
            result["source_warning"] = source_warning
        return result


def _digest_file(path: Union[Path, str]) -> str:
    """Hash a caller-supplied transcript before preparation can dispatch."""
    from clipflow.application.editing.job import _digest

    if Path(path).is_symlink() or not Path(path).is_file():
        raise ValueError("Transcript must be an existing regular JSON file")
    return _digest(path)
