"""Prepare hierarchical visual outlines and whole-outline chapter assemblies."""

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Optional, Sequence, cast

from clipflow.application.editing.attempts import answer_check
from clipflow.application.editing.cache import cached_catalog_request
from clipflow.application.editing.inspection_cache import cached_safe_spans
from clipflow.application.editing.models import AssemblyDecision, AssemblyReason, SequenceOutline
from clipflow.application.editing.prompts import ASSEMBLY_PROMPT, OUTLINE_PROMPT
from clipflow.application.editing.validation import (
    MissingFocus,
    confirmed_assembly_candidates,
    validate_assembly_selection,
    validate_sequence_outline,
)
from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock, read_evidence_image
from clipflow.contracts.sequence import MAX_SEQUENCE_CHAPTERS
from clipflow.contracts.inference import ModelRequest
from clipflow.contracts.media import CandidateSegment, SceneCard
from clipflow.contracts.retiming import available_playback_duration
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.planning import (
    music_cut_points,
    offbeat_cut_options,
    prepare_assembly_proposals,
    prepare_timed_assembly_proposals,
    time_ordered_sequence,
)
from clipflow.planning.defaults import DEFAULT_EDIT_SECONDS, DEFAULT_MIN_HOLD_SECONDS
from clipflow.planning.near_copies import near_copy, swap_near_copies
from clipflow.scenes import SceneDescription, inspect_visual_sources, prepare_description_batch
from clipflow.scenes.adapters.thumbnails import shot_thumbnails

logger = logging.getLogger(__name__)


class _SelectionBudgetExhausted(RuntimeError):
    pass


# Small strips: 85-100 of them fit one outline request (offline 2026-12-04: ~110k tokens).
OUTLINE_CARD_SIZE = (768, 144)


def outline_scene_cards(snapshot: dict[str, Any], shot_ids: Sequence[str], video: Path) -> list[SceneCard]:
    """Return one start/middle/end card per outline scene; ``candidate_index`` is the scene's position.

    Offline 2026-12-04: text-only outlines took a hero-less shot in 3 of 4 runs, outlines with cards in 0 of 4.
    An unreadable video gives no cards, so the outline still runs on descriptions alone.
    """
    from clipflow.scenes import create_scene_cards

    by_id = {s["shot_id"]: CandidateSegment.model_validate(s["candidate"]) for s in snapshot["shots"]}
    width, height = OUTLINE_CARD_SIZE
    try:
        return create_scene_cards(
            [by_id[sid].model_copy(update={"file_path": str(video)}) for sid in shot_ids], width=width, height=height
        )
    except ValueError as error:
        logger.warning("Outline runs without scene cards: %s", error)
        return []


def scope_shot_ids(snapshot: dict, shot_scope: Sequence[str]) -> set:
    """Return a nonempty shot scope after checking every ID belongs to the snapshot.

    :raises ValueError: A string instead of a sequence, an empty scope or an unknown shot ID.
    """
    if isinstance(shot_scope, (str, bytes)) or not shot_scope:
        raise ValueError("Shot scope must be a nonempty sequence of shot IDs")
    scope = set(shot_scope)
    unknown = scope - {s["shot_id"] for s in snapshot["shots"]}
    if unknown:
        raise ValueError(f"Shot scope has {len(unknown)} IDs outside the indexed source")
    return scope


def _catalog_shot_ids(raw: str, aliases: dict) -> str:
    """Replace short scene IDs in an outline answer with catalog shot IDs; unknown IDs stay for validation."""
    try:
        data = json.loads(raw)
    except ValueError:
        return raw
    for chapter in (data.get("chapters") or []) if isinstance(data, dict) else []:
        for need in chapter.get("needs") or []:
            need["supporting_shot_ids"] = [aliases.get(i, i) for i in need.get("supporting_shot_ids") or []]
    return json.dumps(data, ensure_ascii=False)


def _walk_check(raw: str, scenes: list) -> None:
    """Raise when a ready outline cites the scene list in order from its top; see ``outline_walks_list``."""
    from clipflow.application.editing.preflight import outline_walks_list

    outline = json.loads(raw)
    if outline.get("status") == "ready" and (problems := outline_walks_list(outline.get("chapters", []), scenes)):
        raise ValueError(" ".join(problems))


def outline_source(
    video_path,
    catalog_path,
    *,
    theme,
    output_path,
    duration=DEFAULT_EDIT_SECONDS,
    chapter_count=4,
    provider=None,
    prepare_only=False,
    shot_scope: Optional[Sequence[str]] = None,
    beat_grid: Optional[dict] = None,
):
    """Prepare a provider-free request or publish a cached text-only chapter outline.

    :param shot_scope: Shot IDs the outline may see and cite; ``None`` keeps every described shot.
    :raises ValueError: Invalid scope, missing indexed source or an existing output.
    """
    if (
        type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
        or type(chapter_count) is not int
        or not 1 <= chapter_count <= MAX_SEQUENCE_CHAPTERS
        or not isinstance(theme, str)
        or not theme.strip()
    ):
        raise ValueError(f"Use positive finite duration, 1–{MAX_SEQUENCE_CHAPTERS} chapters and a nonempty theme")
    if not prepare_only and provider is None:
        raise ValueError("Outline generation requires an explicitly configured provider")
    source, database, output = (Path(p).resolve() for p in (video_path, catalog_path, output_path))
    if (
        source == database
        or output.suffix.lower() != ".json"
        or output in (source, database)
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new JSON output separate from source and catalog")
    with description_lock(database), SourceCatalog(database) as catalog:
        source_id = fingerprint_source(source)
        snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            raise ValueError("Run index-source before preparing an outline")
        scope = None if shot_scope is None else scope_shot_ids(snapshot, shot_scope)
        scenes: list[dict[str, Any]] = []
        total_raw: float = 0
        for shot in snapshot["shots"]:
            if scope is not None and shot["shot_id"] not in scope:
                continue
            candidate = CandidateSegment.model_validate(shot["candidate"])
            total_raw += candidate.duration
            record = next(
                (r for r in catalog.descriptions_for(shot["shot_id"]) if r["status"] == "ready"), None
            )
            if record is not None:
                description = SceneDescription.model_validate(
                    dict(scene_id=len(scenes), **record["description"])
                )
                scenes.append(
                    dict(
                        shot_id=shot["shot_id"],
                        available_duration=round(candidate.duration, 2),
                        source_start=round(candidate.source_start, 2),
                        source_end=round(candidate.source_end, 2),
                        description=description.model_dump(exclude={"scene_id"}),
                    )
                )
        if len(scenes) > 100:
            raise ValueError(
                "Outline preview supports at most 100 described scenes; summarize larger catalogs first"
            )
        ready_raw = sum(s["available_duration"] for s in scenes)
        total_shots = len(snapshot["shots"]) if scope is None else len(scope)
        capacity = dict(
            total_shots=total_shots,
            ready_shots=len(scenes),
            undescribed_shots=total_shots - len(scenes),
            total_raw_seconds=total_raw,
            ready_raw_seconds=ready_raw,
            raw_capacity_below_target=ready_raw < duration,
            limitation="Raw shot-duration sums are upper bounds, not verified distinct relevant safe capacity.",
        )
        data = dict(
            stage="sequence_outline",
            source_id=source_id,
            analysis_id=snapshot["analysis_id"],
            theme=theme.strip(),
            target_duration=duration,
            requested_chapters=chapter_count,
            capacity=capacity,
            scenes=scenes,
            # Only a fixed music window adds it, so other outline requests keep their cache keys.
            **({"music": beat_grid} if beat_grid else {}),
        )
        # Short IDs: models copy "s12" reliably, while 64-character hashes get mistyped.
        aliases = {f"s{i + 1}": s["shot_id"] for i, s in enumerate(scenes)}
        sent = dict(data, scenes=[
            dict(s, shot_id=alias, scene_id=i) for i, (alias, s) in enumerate(zip(aliases, scenes))
        ])
        cards = [] if prepare_only else outline_scene_cards(snapshot, [s["shot_id"] for s in scenes], source)
        request = ModelRequest(OUTLINE_PROMPT, sent, cards, SequenceOutline,
                               answer_check=answer_check(lambda raw: _walk_check(raw, sent["scenes"])))
        metadata = dict(model_dispatches=0)
        if prepare_only:
            report = dict(
                format=1,
                status="prepared",
                request=data,
                system_prompt=request.system_prompt,
                response_schema=SequenceOutline.model_json_schema(),
                capacity=capacity,
                **metadata,
            )
        else:
            if ready_raw < duration:
                raw = SequenceOutline(
                    status="insufficient_context",
                    summary="Described raw capacity is below target duration.",
                    chapters=[],
                ).model_dump_json()
            else:
                raw, metadata = cached_catalog_request(
                    database.parent, request, provider, "sequence-outlines"
                )
                raw = _catalog_shot_ids(raw, aliases)
                try:
                    validate_sequence_outline(
                        raw, {s["shot_id"] for s in scenes}, duration, chapter_count, require_focus=True
                    )
                except ValueError as error:
                    # Live c589a7ed ch3: one mistyped ID of 24 stopped the song; ask once more.
                    # Live 4157 ch2: focus was missing, yet the hint spoke of shot IDs and the same answer came back.
                    hint = f"{error}." + ("" if isinstance(error, MissingFocus) else
                                          " Every supporting_shot_ids value must be one of the supplied "
                                          f"scene shot_id values, s1 to s{len(aliases)}.")
                    raw = _catalog_shot_ids(provider.generate(request, repair_hint=hint), aliases)
                    metadata = dict(metadata, model_dispatches=metadata["model_dispatches"] + 1)
            try:
                outline, parts = validate_sequence_outline(
                    raw, {s["shot_id"] for s in scenes}, duration, chapter_count, require_focus=True
                )
            except MissingFocus:
                # Live 4157 ch2: two answers without focus sent the chapter to block footage; a plan
                # without the focus check is better than none.
                logger.warning("Outline named no focus after a repair; planning without the focus check")
                outline, parts = validate_sequence_outline(raw, {s["shot_id"] for s in scenes}, duration, chapter_count)
            report = dict(
                format=1,
                source_id=source_id,
                analysis_id=snapshot["analysis_id"],
                theme=theme.strip(),
                target_duration=duration,
                capacity=capacity,
                parts=parts,
                **outline.model_dump(),
                **metadata,
            )
        if scope is not None:
            # Retrieval reads the scope from this report, so later stages search only these shots.
            report["shot_scope"] = sorted(scope)
        if fingerprint_source(source) != source_id:
            raise ValueError("Source changed while preparing the outline")
        write_json_atomic(output, report, ensure_ascii=False, overwrite=False)
        return dict(
            status=report["status"],
            output=str(output),
            model_dispatches=report["model_dispatches"],
            ready_shots=len(scenes),
            raw_seconds=ready_raw,
        )


def between_neighbours(index: int, start: float, starts: list) -> bool:
    """Whether a source start sits between the nearest earlier and later needs' own shots.

    :param starts: Per need, the source starts of its own (trusted) shots; empty lists are skipped.
    """
    before = next((s for s in reversed(starts[:index]) if s), [])
    after = next((s for s in starts[index + 1 :] if s), [])
    return (not before or start >= max(before)) and (not after or start <= min(after))


def assemble_outline(
    retrieval_path,
    catalog_path,
    *,
    output_path,
    provider=None,
    max_model_dispatches=0,
    min_hold=DEFAULT_MIN_HOLD_SECONDS,
    fps=30,
    max_nodes=20000,
    scene_workers=1,
    music_window=None,
    verdicts=("confirmed",),
    auto_select=False,
):
    """Prepare complete safe assignments; default operation makes no provider requests.

    :param music_window: Fixed-window analysis; only assignments that time on its music events are offered.
    :param verdicts: Image-check verdicts allowed into assembly; wider sets build a draft whose
        non-confirmed shots are listed in ``review``.
    :param auto_select: Take the first offered proposal without a model choice, as fast edits do.
    """
    if (
        type(max_model_dispatches) is not int
        or not 0 <= max_model_dispatches <= 1
        or type(fps) is not int
        or fps <= 0
        or type(min_hold) not in (int, float)
        or not math.isfinite(min_hold)
        or min_hold <= 0
        or type(max_nodes) is not int
        or max_nodes < 1
    ):
        raise ValueError("Use a 0–1 selection dispatch budget, positive frame rate and minimum hold")
    if provider is None and max_model_dispatches:
        raise ValueError("Selection dispatch requires an explicit provider")
    path, database, output = (Path(p).resolve() for p in (retrieval_path, catalog_path, output_path))
    if (
        output in (path, database)
        or output.suffix.lower() != ".json"
        or output.exists()
        or output.is_symlink()
    ):
        raise ValueError("Choose a new JSON output separate from retrieval and catalog")
    raw = path.read_bytes()
    retrieved = json.loads(raw)
    if not retrieved.get("parts") or not retrieved.get("chapters") or "retrieval_pool" not in retrieved:
        raise ValueError("Assembly requires a chapter candidate report")
    duration = retrieved["target_duration"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Target duration must be finite and positive")
    dispatches = 0

    class BudgetedProvider:
        name = getattr(provider, "name", "")
        model = getattr(provider, "model", "")

        def generate(self, request):
            nonlocal dispatches
            if dispatches >= max_model_dispatches:
                raise _SelectionBudgetExhausted("No fresh selection dispatch is allowed")
            dispatches += 1
            return provider.generate(request)

    with description_lock(database), SourceCatalog(database) as catalog:
        snapshot = catalog.get_source_analysis(retrieved["source_id"], SOURCE_ANALYSIS_VERSION)
        if snapshot is None or snapshot["analysis_id"] != retrieved["analysis_id"]:
            raise ValueError("Candidate report does not match the indexed source")
        source = Path(snapshot["source_path"])
        if fingerprint_source(source) != retrieved["source_id"]:
            raise ValueError("Source changed since retrieval")
        by_id = {s["shot_id"]: s for s in snapshot["shots"]}
        outline, parts = validate_sequence_outline(
            json.dumps(dict(status="ready", summary=retrieved["summary"], chapters=retrieved["chapters"])),
            set(by_id),
            duration,
            len(retrieved["chapters"]),
        )
        pool, confirmed, ids = confirmed_assembly_candidates(retrieved, parts, set(by_id), verdicts)
        candidates = []
        metadata = {}
        for sid in ids:
            hit = pool[sid]
            record = catalog.get_description(hit["description_key"])
            candidate = CandidateSegment.model_validate(by_id[sid]["candidate"])
            if (
                record is None
                or record["status"] != "ready"
                or record["key"][0] != sid
                or record["evidence"] != hit["evidence"]
                or record["evidence"]["source_range"] != [candidate.source_start, candidate.source_end]
            ):
                raise ValueError("Confirmed candidate evidence is missing, corrupt or misaligned")
            image = read_evidence_image(database.parent, record["evidence"])
            if image is None:
                raise ValueError("Confirmed candidate image is missing or corrupt")
            prepare_description_batch(
                [candidate],
                [SceneCard(0, image, record["evidence"]["mime_type"])],
                [record["evidence"]["sample_times"]],
            )
            candidates.append(candidate)
            metadata[sid] = dict(
                shot_id=sid,
                description_key=record["key"],
                evidence=record["evidence"],
                description=record["description"],
                source_start=candidate.source_start,
                source_end=candidate.source_end,
            )
        safe = (
            cached_safe_spans(candidates, retrieved["source_id"], database.parent,
                              scene_workers=scene_workers, inspect=inspect_visual_sources)
            if candidates
            else {}
        )
        capacity = {
            sid: max((available_playback_duration(a, b, fps=fps) for a, b in safe[str(i)]), default=0)
            for i, sid in enumerate(ids)
        }
        chapter_indices = [p["chapter_index"] for p in parts]
        weights = [c.duration_budget_seconds for c in outline.chapters]
        thumbnails: dict = {}

        def similar(a, b):
            missing = {s: (metadata[s]["source_start"], metadata[s]["source_end"]) for s in (a, b) if s not in thumbnails}
            if missing:
                found = shot_thumbnails(source, missing)
                thumbnails.update({s: found.get(s) for s in missing})
            return near_copy(thumbnails[a], thumbnails[b])

        # Assignment search for one set of per-need options, with the same off-beat and timing rules.
        def search_options(options):
            if music_window is None:
                search = prepare_assembly_proposals(
                    options, chapter_indices, weights, duration=duration, min_hold=min_hold, max_nodes=max_nodes
                )
            else:
                # Shots are chosen together with the music events their cuts land on.
                start = music_window.best_start
                search = prepare_timed_assembly_proposals(
                    options, chapter_indices, weights, duration=duration, min_hold=min_hold, max_nodes=max_nodes,
                    points=music_cut_points(music_window, start, start + duration),
                )
                if search["status"] in ("timing_infeasible", "search_budget_exhausted"):
                    # No set lands on music events alone; allow paid off-beat cuts so events still win.
                    offbeat = offbeat_cut_options(music_window, start, start + duration, fps)
                    search = dict(
                        prepare_timed_assembly_proposals(
                            options, chapter_indices, weights, duration=duration, min_hold=min_hold,
                            max_nodes=max_nodes,
                            points=music_cut_points(music_window, start, start + duration, offbeat["preferred_cuts"]),
                        ),
                        offbeat_fallback=True,
                    )
            if search["proposals"]:
                # Live 33c6c1bb, 8578d5b4: one close-up played twice in a row; swap before the timing check.
                used = {s: (metadata[s]["source_start"], metadata[s]["source_end"])
                        for p in search["proposals"] for s in p["shot_ids"] if s not in thumbnails}
                found = shot_thumbnails(source, used) if used else {}
                thumbnails.update({s: found.get(s) for s in used})
                swapped = [swap_near_copies(p, options, similar) for p in search["proposals"]]
                unique = list({tuple(p["shot_ids"]): p for p, _ in swapped}.values())
                search = dict(search, proposals=unique, near_copy_swaps=[s for _, s in swapped])
            if music_window is not None and search["proposals"]:
                # Safety net: the final timing must accept every offered set.
                position = {sid: i for i, sid in enumerate(ids)}
                start = music_window.best_start
                same_rule = (
                    offbeat_cut_options(music_window, start, start + duration, fps)
                    if search.get("offbeat_fallback")
                    else {}
                )

                def fits(proposal):
                    try:
                        time_ordered_sequence(
                            music_window,
                            [safe[str(position[sid])] for sid in proposal["shot_ids"]],
                            duration=duration,
                            min_hold=min_hold,
                            fps=fps,
                            fixed_start=music_window.best_start,
                            chapter_indices=chapter_indices,
                            chapter_durations=proposal["chapter_durations"],
                            **same_rule,
                        )
                        return True
                    except ValueError:
                        return False

                timed = [p for p in search["proposals"] if fits(p)]
                search = dict(
                    search,
                    proposals=timed[:3],
                    untimed_proposals=len(search["proposals"]) - len(timed),
                    status=search["status"] if timed else "timing_infeasible",
                )
            return search

        verdict_of = {(i, c["shot_id"]): c["verdict"] for i, p in enumerate(retrieved["parts"]) for c in p["candidates"]}
        similarity_of = {
            (i, c["shot_id"]): c.get("semantic_similarity") or 0.0
            for i, p in enumerate(retrieved["parts"]) for c in p["candidates"]
        }
        trusted = [[sid for sid in group if verdict_of[i, sid] == "confirmed"] for i, group in enumerate(confirmed)]
        # First pass: a widened need does not take a shot confirmed for another need, which would
        # widen that need too. Second pass allows it when the first cannot time the chapter.
        taken = {sid for group in trusted for sid in group}
        wide = [[sid for sid in group if sid in trusted[i] or sid not in taken] for i, group in enumerate(confirmed)]

        def options_for(widened):
            return [
                [
                    dict(shot_id=sid, capacity=max(0, capacity[sid]), score=similarity_of[i, sid])
                    for sid in (wide[i] if i in widened else trusted[i])
                ]
                for i in range(len(confirmed))
            ]

        widened: set = set()
        search = search_options(options_for(widened))
        if tuple(verdicts) != ("confirmed",) and not search["proposals"]:
            # Widen one need at a time, largest capacity gain first, so few shots need human review.
            def gain(i):
                best = max((capacity[s] for s in wide[i]), default=0)
                return best - max((capacity[s] for s in trusted[i]), default=0)

            # Live 000d ch0: 9 widened hits came from anywhere in the source; 6 cuts jumped back in time.
            # A widened need first takes hits that sit between its neighbours' own shots.
            starts = [[metadata[s]["source_start"] for s in group] for group in trusted]
            ordered = [
                [sid for sid in group if sid in trusted[i] or between_neighbours(i, metadata[sid]["source_start"], starts)]
                for i, group in enumerate(wide)
            ]
            for wide in (ordered, wide, confirmed):  # in-order hits first, then any hit, as before
                widened = set()
                for i in sorted((i for i in range(len(parts)) if gain(i) > 0), key=gain, reverse=True):
                    widened.add(i)
                    search = search_options(options_for(widened))
                    if search["proposals"]:
                        break
                if search["proposals"]:
                    break
        status = "assembly_prepared" if search["proposals"] else search["status"]
        audit = None
        selection = None
        if auto_select and search["proposals"]:
            # Fast edits: the outline already chose each shot from its card; the first timed set stands.
            selection = AssemblyDecision(
                status="ready",
                proposal_index=0,
                summary="First timed proposal, chosen without a model review.",
                reasons=[
                    AssemblyReason(part_index=i, purpose=p["purpose"], transition_reason="Fast edit: not reviewed.")
                    for i, p in enumerate(parts)
                ],
            )
            status = validate_assembly_selection(selection, len(search["proposals"]), len(parts))
        elif provider is not None and search["proposals"]:
            proposal_ids = list(
                dict.fromkeys(sid for proposal in search["proposals"] for sid in proposal["shot_ids"])
            )
            request = ModelRequest(
                ASSEMBLY_PROMPT,
                dict(
                    theme=retrieved.get("theme", ""),
                    summary=outline.summary,
                    target_duration=duration,
                    chapters=[c.model_dump() for c in outline.chapters],
                    parts=parts,
                    candidates=[
                        dict(shot_id=sid, description=metadata[sid]["description"], capacity=capacity[sid])
                        for sid in proposal_ids
                    ],
                    proposals=search["proposals"],
                ),
                [],
                AssemblyDecision,
            )
            encoded_request = json.dumps(
                {
                    "prompt": request.system_prompt,
                    "schema": AssemblyDecision.model_json_schema(),
                    "storyboard": request.storyboard,
                },
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
            if len(encoded_request) > 128_000:
                raise ValueError("Assembly selection request exceeds context budget")
            try:
                response, audit = cached_catalog_request(
                    database.parent, request, BudgetedProvider(), "chapter-assembly"
                )
                selection = AssemblyDecision.model_validate_json(response)
                status = validate_assembly_selection(selection, len(search["proposals"]), len(parts))
            except _SelectionBudgetExhausted:
                status = "selection_pending"
        report = dict(
            search,
            format=1,
            status=status,
            retrieval_sha256=hashlib.sha256(raw).hexdigest(),
            source_id=retrieved["source_id"],
            analysis_id=retrieved["analysis_id"],
            theme=retrieved.get("theme", ""),
            target_duration=duration,
            summary=outline.summary,
            chapters=[c.model_dump() for c in outline.chapters],
            parts=[
                dict(
                    p,
                    allowed_shot_ids=[
                        sid for sid in (wide[i] if i in widened else trusted[i]) if capacity[sid] >= min_hold
                    ],
                )
                for i, p in enumerate(parts)
            ],
            model_dispatches=dispatches,
            fps=fps,
            safe_spans={sid: safe[str(i)] for i, sid in enumerate(ids)},
            candidates=list(metadata.values()),
            selection_audit=audit,
            limitations=[
                "Capacity-feasible assembly is not a musical timeline or render plan.",
                "Search explores a bounded proposal set, not a guaranteed artistic optimum.",
                "Trimmed subranges have not been reverified for action coverage.",
            ],
        )
        if selection is not None:
            report["editorial_summary"] = selection.summary
        if status == "assembled_untimed":
            selected_decision = cast(AssemblyDecision, selection)
            chosen = search["proposals"][selected_decision.proposal_index]
            report["chapter_durations"] = chosen["chapter_durations"]
            seen_at = {(i, c["shot_id"]): c.get("visible", "throughout")
                       for i, p in enumerate(retrieved["parts"]) for c in p["candidates"]}
            report["shots"] = [
                dict(
                    metadata[sid],
                    **reason.model_dump(),
                    **({"ramp": parts[i]["ramp"]} if parts[i].get("ramp") else {}),
                    chapter_index=parts[i]["chapter_index"],
                    safe_capacity=capacity[sid],
                    visible=seen_at.get((i, sid), "throughout"),
                )
                for i, (sid, reason) in enumerate(zip(chosen["shot_ids"], selected_decision.reasons))
            ]
            if tuple(verdicts) != ("confirmed",):
                checked = {(i, c["shot_id"]): c for i, p in enumerate(retrieved["parts"]) for c in p["candidates"]}
                report["draft"] = True
                report["review"] = [
                    dict(
                        part_index=i,
                        purpose=parts[i]["purpose"],
                        shot_id=s["shot_id"],
                        source_start=s["source_start"],
                        source_end=s["source_end"],
                        verdict=checked[i, s["shot_id"]]["verdict"],
                        reason=checked[i, s["shot_id"]]["reason"],
                    )
                    for i, s in enumerate(report["shots"])
                    if checked[i, s["shot_id"]]["verdict"] != "confirmed"
                ]
        if fingerprint_source(source) != retrieved["source_id"] or path.read_bytes() != raw:
            raise ValueError("Source or candidate report changed during assembly")
        write_json_atomic(output, report, ensure_ascii=False, overwrite=False)
        return dict(
            status=status,
            output=str(output),
            proposals=len(search["proposals"]),
            selected=len(report.get("shots", [])),
            model_dispatches=dispatches,
        )
