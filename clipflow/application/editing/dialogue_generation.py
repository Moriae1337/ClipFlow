"""Compose source-backed dialogue reviews into an ordinary editable catalog plan."""

import json
import math
import os
import shutil
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

from clipflow.application.dialogue_music_reviews import build_dialogue_music_review, load_music_review
from clipflow.application.dialogue_reviews import build_dialogue_review
from clipflow.application.dialogue_story_reviews import build_dialogue_story_review, load_story_review
from clipflow.application.editing.dialogue_timing import _catalog_stamp, build_dialogue_timing_review
from clipflow.application.editing.false_descriptions import retire_false_descriptions
from clipflow.application.editing.job import CatalogJob, _BudgetExhausted, _digest
from clipflow.catalog import SourceCatalog, fingerprint_source
from clipflow.catalog.cache import description_lock
from clipflow.contracts.plan import DialogueOverlay, EditPlan
from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue import DialogueOption, isolate_selected_dialogue
from clipflow.dialogue.preparation.validation import validate_transcript
from clipflow.dialogue.story.line_checks import check_line
from clipflow.dialogue.store import save_transcript
from clipflow.infrastructure.cache import VideoAnalysisCache
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering import render_preview
from clipflow.rendering.voice_levels import audible_tail, fit_voice_mix


def scene_shots_without_description(catalog_path, source_id: str, moments_report) -> list[str]:
    """Return undescribed shots of every candidate line's own scene, in source order.

    A scene is the shots overlapping the line's original speech plus one shot on each side.
    """
    from clipflow.application.editing.dialogue_timing import own_scene
    from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION

    moments = json.loads(Path(moments_report).read_text(encoding="utf-8"))["moments"]
    with SourceCatalog(catalog_path) as catalog:
        snapshot = catalog.get_source_analysis(source_id, SOURCE_ANALYSIS_VERSION)
        if snapshot is None:
            return []
        shots = [
            dict(shot_id=s["shot_id"], source_start=s["candidate"]["source_start"],
                 source_end=s["candidate"]["source_end"])
            for s in snapshot["shots"]
        ]
        wanted = {sid for m in moments for sid in own_scene(shots, m["option"])}
        return [
            s["shot_id"]
            for s in shots
            if s["shot_id"] in wanted
            and not any(r["status"] == "ready" for r in catalog.descriptions_for(s["shot_id"]))
        ]


def analyze_music_with_activity(*args, **kwargs):
    from clipflow.music import analyze_music_with_activity as fn

    return fn(*args, **kwargs)


def generate_dialogue_edit(
    video,
    audio,
    output,
    *,
    catalog_path,
    theme,
    provider,
    duration,
    max_model_dispatches,
    chapter_count=1,
    interpretation_path=None,
    transcript_path=None,
    render=False,
    encoder=None,
    check_cancelled=None,
    dialogue_retrieval=False,
    voice_budget_seconds=None,
    dialogue_keywords=None,
    scene_workers: int = 1,
    voice_story=None,
    music_start=None,
    shot_scope=None,
    known_talking=None,
    plan_attempts=None,
    trust_outline=False,
):
    """Build a complete voice-over trial with cumulative budgeting and verified stems.

    :param check_cancelled: Raises before new inference and after native operations.
    :param voice_story: A ready ``stories.json`` (one song chapter's lines); line search and story choice are skipped.
    :param music_start: Song second where this trial's music window starts, instead of the song's best window.
    :param shot_scope: Shot ids the trial may cut; only their descriptions must stay unchanged.
    :param known_talking: Returns shots seen elsewhere with a talking face, for the draft.
    :param plan_attempts: Joint plans to try before the draft; ``None`` keeps three.
    :param trust_outline: Use the joint outline's card-chosen shots without image checks.
    :returns: Planned/rendered trial or an explicit unsuccessful editorial outcome.
    """

    if type(chapter_count) is not int or not 1 <= chapter_count <= 8:
        raise ValueError("Use 1-8 dialogue chapters")

    video, audio, output = (Path(p).resolve() for p in (video, audio, output))
    directory = output.with_suffix(".catalog-job")
    transcript_path = Path(transcript_path).resolve() if transcript_path else None
    check = check_cancelled or (lambda: None)
    identity = dict(
        version=3,
        operation="dialogue-generation",
        source=fingerprint_source(video),
        audio=fingerprint_source(audio),
        theme=theme,
        duration=duration,
        catalog=str(catalog_path),
        provider=provider.name,
        model=provider.model,
        transcript_sha256=_digest(transcript_path) if transcript_path else None,
        interpretation_sha256=_digest(interpretation_path) if interpretation_path else None,
        mix="existing-ffmpeg-speech-v1-voice075-music1",
    )
    if dialogue_retrieval:
        # Without a budget the voice may fill the edit; the story prompt keeps room for action.
        budget = voice_budget_seconds if voice_budget_seconds is not None else duration
        if type(budget) not in (int, float) or not math.isfinite(budget) or not 0 < budget <= duration:
            raise ValueError("Voice budget must be positive and not exceed clip duration")
        identity.update(version=4, retrieval=True, voice_budget_seconds=budget, keywords=dialogue_keywords)
    identity["story_context_recipe"] = 1
    # Song chapters only; other trials keep their identities and caches.
    if voice_story is not None:
        identity["voice_story_sha256"] = _digest(voice_story)
    if music_start is not None:
        identity["music_start"] = music_start
    if shot_scope is not None:
        identity["shot_scope"] = sorted(shot_scope)
    scope = set(shot_scope) if shot_scope is not None else None
    state_path = directory / "state.json"
    if chapter_count != 1:
        identity["chapter_count"] = chapter_count
    with description_lock(state_path):
        state: dict[str, Any] = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else dict(identity=identity, attempts=[], stages={}, published={})
        )
        if state["identity"] != identity:
            raise ValueError("Dialogue generation inputs changed; use a new output")
        run = CatalogJob(directory, state_path, state)
        run.save()
        budgeted = run.budgeted_provider(provider, max_model_dispatches)
        stem_proofs: dict[str, str] = {}

        def unchanged():
            check()
            for asset_path, digest in stem_proofs.items():
                asset = Path(asset_path)
                if asset.is_symlink() or not asset.is_file() or _digest(asset) != digest:
                    raise ValueError("Selected voice stem changed")
            if (
                fingerprint_source(video) != identity["source"]
                or fingerprint_source(audio) != identity["audio"]
                or (transcript_path and _digest(transcript_path) != identity["transcript_sha256"])
                or (interpretation_path and _digest(interpretation_path) != identity["interpretation_sha256"])
            ):
                raise ValueError("Dialogue source, transcript or music changed")
            proof = state.get("story_catalog")
            if proof is not None:
                snapshot, stamp = _catalog_stamp(catalog_path, identity["source"], scope)
                current = dict(
                    analysis_id=snapshot["analysis_id"],
                    descriptions_sha256=stamp,
                )
                if current != proof:
                    raise ValueError("Story catalog evidence changed; use a new output")

        class GuardedProvider:
            name, model = provider.name, provider.model

            def generate(self, request, repair_hint=None):
                unchanged()
                return budgeted.generate(request, repair_hint)

        guarded = GuardedProvider()

        for name in ("moments", "stories", "fit", "joint", "cache"):
            target = directory / name
            if target.is_symlink() or target.resolve().parent != directory:
                raise ValueError("Nested review directory escaped the job")
            owned = state.setdefault("children", [])
            if name not in owned:
                if target.exists():
                    raise ValueError("Unowned nested review directory: " + name)
                owned.append(name)
                run.save()
            target.mkdir(exist_ok=True)
            for child in target.rglob("*"):
                if child.is_symlink() or not child.resolve().is_relative_to(directory):
                    raise ValueError("Nested review artifact escaped the job")
        for destination, digest in state["published"].items():
            if (
                Path(destination).is_symlink()
                or not Path(destination).is_file()
                or _digest(destination) != digest
            ):
                raise ValueError("Published dialogue output changed")

        def step(name, operation, proof=None):
            unchanged()
            value = run.step(name, operation, proof)
            unchanged()
            return value

        def transcribe(path):
            document = load_or_transcribe_dialogue_document(
                video,
                transcript_path,
                cache_dir=directory / "cache",
                source_path_str=identity["source"],
                check_cancelled=unchanged,
            )
            write_json_atomic(path, document, overwrite=False)

        def measure(path):
            if music_start is not None:
                # A song chapter keeps its own music window instead of the song's best one.
                window = dict(start=music_start, end=music_start + duration)
            else:
                window = measure_dialogue_music_window(
                    audio, duration, include_music_context=bool(dialogue_retrieval)
                )
            write_json_atomic(path, window, overwrite=False)

        def failed(result, stage):
            return run.result(result["status"], stage=stage, evidence=result.get("report", result.get("job")))

        try:
            _, transcript = step("transcript", transcribe)
            analysis = SpeechAnalysis.model_validate(transcript)
            validate_transcript(analysis)
            unchanged()

            with SourceCatalog(catalog_path) as catalog:
                transcript_id = save_transcript(
                    catalog.connection,
                    identity["source"],
                    analysis,
                )

            unchanged()

            saved_id = state.get("transcript_id")
            if saved_id is not None and saved_id != transcript_id:
                raise ValueError("Stored transcript revision changed")

            if saved_id is None:
                state["transcript_id"] = transcript_id
                run.save()

            retrieval = None
            if dialogue_retrieval:
                _, window = step("music-window", measure)
                retrieval = dict(
                    catalog_path=str(catalog_path),
                    transcript_ids=[transcript_id],
                    keywords=dialogue_keywords,
                    brief=theme,
                    target_duration_seconds=duration,
                    voice_budget_seconds=budget,
                    voice_budget_source="explicit"
                    if voice_budget_seconds is not None
                    else "default_edit_length",
                    music_context=window["music_context"],
                )
            if voice_story is not None:
                # The song already chose its story; this chapter tells only its own lines.
                _, origin = load_story_review(Path(voice_story))
                moments = dict(status="review_ready", moment_count=1, report=str(origin))
            else:
                moments = build_dialogue_review(
                    video,
                    analysis,
                    directory / "moments",
                    provider=guarded,
                    cache_root=directory / "cache",
                    max_model_requests=100,
                    max_duration=min(20, duration),
                    check_cancelled=unchanged,
                    **({"retrieval": retrieval} if retrieval is not None else {}),
                    **(
                        {"speaker_attribution": transcript["speaker_attribution"]}
                        if transcript.get("speaker_attribution") is not None
                        else {}
                    ),
                )
            unchanged()
            if moments["status"] != "review_ready":
                return failed(moments, "moments")
            if moments["moment_count"] == 0:
                return run.result("no_usable_voice", stage="moments", evidence=moments["report"])
            # A song chapter's lines lie in its blocks, which generate_edit described before this trial.
            if "story_catalog" not in state and voice_story is None:
                missing = scene_shots_without_description(catalog_path, identity["source"], moments["report"])
                if missing:
                    from clipflow.application.sources.descriptions import describe_source

                    # Live 47800a53: the line's own shots had no description, so the outline never saw them.
                    describe_source(
                        video, catalog_path, guarded, selected_shot_ids=missing, reuse_ready=True, batch_size=15
                    )
                    unchanged()
            snapshot, stamp = _catalog_stamp(catalog_path, identity["source"], scope)
            state.setdefault(
                "story_catalog",
                dict(
                    analysis_id=snapshot["analysis_id"],
                    descriptions_sha256=stamp,
                ),
            )
            run.save()
            # Lines are chosen from the transcript alone; shots matter only for the picture, later.
            if voice_story is not None:
                stories = dict(status="review_ready", report=str(Path(voice_story).resolve()))
            else:
                stories = build_dialogue_story_review(
                    moments["report"],
                    theme,
                    directory / "stories",
                    provider=guarded,
                    cache_root=directory / "cache",
                    max_model_requests=100,
                )
            unchanged()
            if stories["status"] != "review_ready":
                return failed(stories, "stories")
            if not dialogue_retrieval:
                _, window = step("music-window", measure)
            fit = build_dialogue_music_review(
                stories["report"],
                audio,
                window["start"],
                window["end"],
                directory / "fit",
                provider=guarded,
                cache_root=directory / "cache",
                interpretation_path=interpretation_path,
                max_model_requests=100,
                check_cancelled=unchanged,
            )
            if fit["status"] != "review_ready":
                return failed(fit, "music_fit")
            fit_data, story, _ = load_music_review(Path(fit["report"]), audio)
            index = fit_data["fit"]["selected_proposal"]
            if index is None:
                index = next(
                    (
                        a["proposal_index"]
                        for a in fit_data["fit"]["assessments"]
                        if a["verdict"] != "reject" and a["region_start"] is not None
                    ),
                    None,
                )
            if index is None:
                return run.result("no_usable_voice", stage="music_fit", evidence=fit["report"])
            joint = build_dialogue_timing_review(
                fit["report"],
                audio,
                index,
                catalog_path,
                directory / "joint",
                provider=guarded,
                max_model_requests=100,
                encoder=encoder,
                render=False,
                chapter_count=chapter_count,
                check_cancelled=unchanged,
                scene_workers=scene_workers,
                **({"shot_scope": list(shot_scope)} if shot_scope is not None else {}),
                known_talking=known_talking,
                **({"plan_attempts": plan_attempts} if plan_attempts is not None else {}),
                **({"trust_outline": True} if trust_outline else {}),
                chapter_theme=theme,
            )
            # Live e9bf737e: false descriptions failed every run; the next run describes those shots again.
            unchanged()  # any change from outside the job still fails here
            retire_false_descriptions(directory / "joint", catalog_path, encoder)
            # Live 6dc96c0a: the job's own retirement changed the stamp and stopped the next step.
            snapshot, stamp = _catalog_stamp(catalog_path, identity["source"], scope)
            state["story_catalog"] = dict(analysis_id=snapshot["analysis_id"], descriptions_sha256=stamp)
            run.save()
            if joint["status"] != "review_ready":
                return failed(joint, "joint_timing")
            joint_path = Path(joint["report"])
            joint_data = json.loads(joint_path.read_text(encoding="utf-8"))
            by_id = {m["option"]["cue_id"]: m["option"] for m in story["moments"]}
            options = [DialogueOption(**by_id[v["cue_id"]]) for v in joint_data["voices"]]

            def isolate(path):
                payload = isolate_verified_dialogue_stems(
                    options,
                    directory,
                    check_cancelled=unchanged,
                    joint_sha256=_digest(joint_path),
                )
                write_json_atomic(path, payload, overwrite=False)

            _, isolated = step(
                "isolated",
                isolate,
                dict(joint_sha256=_digest(joint_path), selected=[asdict(o) for o in options]),
            )
            plan, report = build_verified_dialogue_package(
                directory=directory,
                joint_data=joint_data,
                isolated=isolated,
                source_id=identity["source"],
                audio_id=identity["audio"],
                index=index,
                selected_proposal=fit_data["fit"]["selected_proposal"],
                retrieval=retrieval if dialogue_retrieval else None,
                voice_budget_seconds=budget if dialogue_retrieval else None,
                moments_report=moments["report"],
                stories_report=stories["report"],
                fit_report=fit["report"],
                joint_report=joint["report"],
                stem_proofs=stem_proofs,
            )

            def voice_mix(path):
                write_json_atomic(path, dict(mix=fit_voice_mix(plan)), overwrite=False)

            # Live diavolo runs: lines sat only 4-5 dB over the ducked chorus; lift each quiet line alone.
            # Live c64e68e7: the last line stayed 2 dB over the drop at the gain ceiling; duck deeper there.
            _, fitted = step("voice-mix", voice_mix)
            levels = None
            if fitted["mix"] is not None:
                gains, ducks, levels = fitted["mix"]["gains"], fitted["mix"]["ducks"], fitted["mix"]["levels"]
                plan = plan.model_copy(update={"dialogue_overlays": [
                    o.model_copy(update={"gain": g, "music_duck": d})
                    for o, g, d in zip(plan.dialogue_overlays, gains, ducks)]})
                report["mix"]["voice_gains"] = gains
                report["mix"]["music_ducks"] = ducks
            voices = joint_data["voices"]
            checks = [check_line(plan, v, transcript, level)
                      for v, level in zip(voices, levels or [None] * len(voices))]
            report["line_checks"] = checks
            # Failing lines go to a human; the edit itself is kept.
            report["line_review"] = [
                dict(cue_id=c["cue_id"], failed=[k for k, ok in c["passes"].items() if ok is False])
                for c in checks if False in c["passes"].values()
            ]

            def ready(path):
                write_json_atomic(
                    path,
                    dict(plan=plan.model_dump(), report=report, timing=joint_data["timing"]),
                    ensure_ascii=False,
                    overwrite=False,
                )

            _, prepared = step("ready", ready)
            rendered = None
            if render:

                def render_operation(path):
                    target = directory / ("preview-" + uuid4().hex + ".mp4")
                    render_preview(plan, str(target))
                    unchanged()
                    write_json_atomic(
                        path,
                        dict(preview=str(target), artifacts={target.name: _digest(target)}),
                        overwrite=False,
                    )

                _, rendered = step("render", render_operation)
            unchanged()
            destinations = {
                "plan": output.with_suffix(".edit_plan.json"),
                "timing": output.with_suffix(".timing.json"),
                "report": output.with_suffix(".dialogue.json"),
            }
            for key, destination in destinations.items():
                if destination.is_symlink():
                    raise ValueError("Dialogue publication changed to a symlink")
                if destination.exists():
                    if json.loads(destination.read_text(encoding="utf-8")) != prepared[key]:
                        raise ValueError("Refusing to overwrite changed dialogue output")
                else:
                    write_json_atomic(destination, prepared[key], ensure_ascii=False, overwrite=False)
                state["published"][str(destination)] = _digest(destination)
                run.save()
                unchanged()
            if rendered:
                if output.exists() and _digest(output) != _digest(rendered["preview"]):
                    raise ValueError("Refusing to overwrite changed preview")
                if not output.exists():
                    staging = output.with_name(output.name + "." + uuid4().hex + ".pending")
                    try:
                        shutil.copyfile(rendered["preview"], staging)
                        unchanged()
                        os.link(staging, output)
                    finally:
                        staging.unlink(missing_ok=True)
                state["published"][str(output)] = _digest(output)
                run.save()
            unchanged()
            report = json.loads(destinations["report"].read_text(encoding="utf-8"))
            review = report["trim_review"]
            # The MCP job reads only this status; without it the agent reported a draft as a finished edit.
            draft = report["quality_status"] == "draft_needs_review" or bool(review)
            return run.result(
                "draft_needs_review" if draft else ("rendered" if rendered else "planned"),
                **(dict(review=review) if draft else {}),
                plan=str(destinations["plan"]),
                timing=str(destinations["timing"]),
                dialogue_report=str(destinations["report"]),
                **({"preview": str(output)} if rendered else {}),
            )
        except _BudgetExhausted:
            return run.result("budget_exhausted")


def load_or_transcribe_dialogue_document(
    video,
    transcript_path,
    *,
    cache_dir,
    source_path_str,
    check_cancelled=None,
):
    """Load and validate an explicit transcript JSON or transcribe the owned video source."""
    check = check_cancelled or (lambda: None)
    attribution = None
    if transcript_path:
        document = json.loads(Path(transcript_path).read_text(encoding="utf-8"))
        analysis = SpeechAnalysis.model_validate(document)
        attribution = document.get("speaker_attribution")
        if attribution is not None:
            from clipflow.dialogue.speakers import validate_attribution

            validate_attribution(attribution, analysis, source_path_str)
    else:
        from clipflow.bootstrap import create_dialogue_preparation_service

        service = create_dialogue_preparation_service(VideoAnalysisCache(Path(cache_dir)))
        try:
            analysis = service.transcribe_sources([Path(video)])[str(Path(video))]
        finally:
            service.close()
        if isinstance(analysis, Exception):
            raise analysis
        if analysis is None:
            raise ValueError("Source has no readable dialogue audio")
    if Path(analysis.file_path).resolve() != Path(video).resolve():
        raise ValueError("Transcript belongs to a different source")
    check()
    document = analysis.model_dump()
    if attribution is not None:
        document["speaker_attribution"] = attribution
    return document


def measure_dialogue_music_window(audio, duration, *, include_music_context=False):
    """Analyze the target music track window and optionally extract compact music structure facts."""
    music = analyze_music_with_activity(str(audio), target_window=duration).music
    if music.best_start + duration > music.duration + 1e-6:
        raise ValueError("Requested dialogue music window exceeds available audio")
    window = dict(start=music.best_start, end=music.best_start + duration)
    if include_music_context:
        window["music_context"] = dict(
            start=window["start"],
            end=window["end"],
            axis="original_music_seconds",
            bpm=getattr(music, "bpm", None),
            sections=[
                section.model_dump(mode="json")
                for section in getattr(music, "sections", [])
                if section.start < window["end"] and section.end > window["start"]
            ][:8],
            evidence_kind="computed_timing_and_structure",
        )
    return window


def isolate_verified_dialogue_stems(
    options,
    directory,
    *,
    check_cancelled=None,
    joint_sha256,
):
    """Isolate selected dialogue stems into an owned directory and verify complete WAV coverage."""
    from clipflow.bootstrap import create_dialogue_separator

    check = check_cancelled or (lambda: None)
    if not options:  # A voice-free draft has no lines to separate.
        return dict(stems={}, selected=[], joint_sha256=joint_sha256)
    directory = Path(directory)
    target = directory / ("stems-" + uuid4().hex)
    target.mkdir()
    stems = isolate_selected_dialogue(
        options, [o.cue_id for o in options], target, separator=create_dialogue_separator()
    )
    check()
    if set(stems) != {o.cue_id for o in options}:
        raise ValueError("Complete selected-story stem coverage is required")
    records = {}
    for option in options:
        stem = stems[option.cue_id]
        asset = Path(stem.asset_path)
        if asset.is_symlink() or not asset.is_file() or asset.resolve().parent != target.resolve():
            raise ValueError("Voice stem must be an owned local asset")
        if (
            not all(math.isfinite(t) for t in (stem.source_start, stem.source_end))
            or stem.source_start < 0
            or abs(stem.source_end - stem.source_start - (option.source_end - option.source_start)) > 1e-6
        ):
            raise ValueError("Voice stem must preserve the complete selected interval")
        with wave.open(str(asset)) as wav:
            length = wav.getnframes() / wav.getframerate()
            tolerance = 2 / wav.getframerate()
        if stem.source_end > length + tolerance:
            raise ValueError("Voice stem is truncated; complete interval required")
        records[option.cue_id] = dict(asdict(stem), sha256=_digest(asset))
    return dict(stems=records, selected=[asdict(o) for o in options], joint_sha256=joint_sha256)


def build_verified_dialogue_package(
    *,
    directory,
    joint_data,
    isolated,
    source_id,
    audio_id,
    index,
    selected_proposal,
    retrieval,
    voice_budget_seconds,
    moments_report,
    stories_report,
    fit_report,
    joint_report,
    stem_proofs=None,
):
    """Verify isolated stem digests and build the validated EditPlan and dialogue report payload."""
    directory = Path(directory)
    overlays = []
    voices = joint_data["voices"]
    plan_end = max(c["timeline_end"] for c in joint_data["plan"]["clips"])
    for i, voice in enumerate(voices):
        stem = isolated["stems"][voice["cue_id"]]
        asset = Path(stem["asset_path"])
        asset.resolve().relative_to(directory.resolve())
        if asset.is_symlink() or _digest(asset) != stem["sha256"]:
            raise ValueError("Selected voice stem changed")
        if stem_proofs is not None:
            stem_proofs[str(asset)] = stem["sha256"]
        length = stem["source_end"] - stem["source_start"]
        # The tail may not reach the next line or run past the picture.
        room = min(voices[i + 1]["timeline_start"] if i + 1 < len(voices) else plan_end, plan_end) - (
            voice["timeline_start"] + length
        )
        tail = max(0.0, min(audible_tail(stem["asset_path"], stem["source_start"], stem["source_end"]), room))
        overlays.append(
            DialogueOverlay(
                asset_path=stem["asset_path"],
                source_start=stem["source_start"],
                source_end=stem["source_end"] + tail,
                timeline_start=voice["timeline_start"],
                gain=0.75,
            )
        )
    plan = EditPlan.model_validate(
        dict(joint_data["plan"], dialogue_overlays=[o.model_dump() for o in overlays])
    )
    report = dict(
        version=1,
        quality_status="draft_needs_review" if joint_data.get("draft") else "needs_audition",
        **({"draft": joint_data["draft"]["reason"]} if joint_data.get("draft") else {}),
        semantic_approval=False,
        # Shots whose final trim the image check could not confirm; a human should look at them.
        trim_review=joint_data.get("review_parts", []),
        selection_source="automatic_fit_hypothesis" if selected_proposal is not None else "automatic_trial",
        proposal_index=index,
        voices=[
            dict(
                v,
                original_audio_asset=v["audio_asset"],
                audio_asset=isolated["stems"][v["cue_id"]]["asset_path"],
                mix_kind="selected_separated_stem",
            )
            for v in joint_data["voices"]
        ],
        stems=isolated["stems"],
        source_id=source_id,
        **(
            {"retrieval": retrieval, "voice_budget_seconds": voice_budget_seconds}
            if retrieval is not None
            else {}
        ),
        audio_id=audio_id,
        evidence=dict(
            moments=moments_report,
            stories=stories_report,
            music_fit=fit_report,
            joint=joint_report,
        ),
        mix=dict(
            music_gain=1.0,
            voice_gain=0.75,
            voice_kind="demucs_selected_stems",
            ffmpeg="highpass/lowpass/dynaudnorm/fades and 0.95 limiter; no ducking",
            after_effects="Editable stems and linear gains; FFmpeg DSP/limiter are not applied",
            intelligibility="Human listening required; separation can alter delivery",
        ),
    )
    return plan, report


def render_dialogue_preview(plan, target):
    """Render a dialogue EditPlan through the module preview renderer hook."""
    render_preview(plan, str(target))
