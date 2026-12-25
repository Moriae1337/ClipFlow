"""Give an agent the guidance for a step inside the reply of the tool it just used.

Clients cut long server instructions, but agents read the start of a tool reply. Each text appears once per
context window and stays short, because agents often print only the first several hundred characters.
"""

import json
from weakref import WeakKeyDictionary

from clipflow.setup import taste

STEPS = (
    "1 Look at candidate shots and the song. "
    "2 Decide what the viewer should remember, how it opens, the strongest moment and the ending. "
    "On a new edit name it for the Live player with review_edit.workflow op=announce and title. "
    "3 Cut on reviewed shots. Never show someone speaking without that voice: use the line or another shot. "
    "4 Sound: one intelligible source line, ambience and effects on visible contacts. "
    "5 Picture: grade every full edit. Try a motion change, a subject mask and one VFX against the clean shot and "
    "keep the better. "
    "6 On the first full draft call review_edit.workflow op=start and follow next. "
    "7 Export, check frames and sound of that file, then read Live comments with op=feedback."
)
GRAPHICS = (
    "When the brief needs graphics, use HyperFrames for motion design, titles, logos, charts and other 2D graphics, also "
    "full-frame ones, and Blender for 3D. Both run through design_graphics: read the clipflow-motion-design skill first. "
    "Draw frames with your own script only if the engine is not configured or its render is cancelled, and tell the user."
)
WAITING = "In Codex set yield_time_ms=300000 on exec and wait instead of polling."
REPEATED = "Your context was compacted, so this is shown again. Continue the edit where it stopped."

# Each entry names the calls that begin a step and what to know then.
ADVICE = (
    (("inspect_scene.view", "inspect_scene.prepare", "inspect_scene.reel"),
     "Compare up to 16 candidates in one shots list, beyond the first obvious ones, and check approach, action and "
     "reaction. Open one shot alone only if a choice stays unclear. For a long passage ask for one overview of up to 96 "
     "frames. If the language or audio stream is ambiguous, check streams."),
    (("inspect_scene.lines",),
     "Word timings only locate a line. Look at the speaker and listen across both word edges: a transcript cannot prove "
     "visible speech or lip sync."),
    (("inspect_music.structure", "inspect_music.cues"),
     "Choose the section by structure, energy, accents and pauses. Start cues with options.view=\"summary\" and read "
     "detail only around key moments."),
    (("plan_cut",),
     "Place impacts and reveals on audible accents, give faces time to read and check screen direction across cuts. "
     "Include an intelligible source line with complete word edges. A moment hit guides timing, cut_times fixes a "
     "boundary. Keep source, music and edit time distinct."),
    (("check_cut",),
     "Judge the placed clips and every visible speaking passage. Restore missing words or change the shot, never invent "
     "speech. Then use preview_edit with wait_seconds=90."),
    (("preview_edit",),
     "This draft has picture and lines. A full edit still needs ambience, sound design, a motion check and a grade "
     "before review. Carry the chosen timing, dialogue and effects into the project. Omit width, height, fps and crf "
     "unless the brief sets them."),
    (("prepare_audio.compare", "prepare_audio.separate", "prepare_audio.align"),
     "Take ambience from BandIt and choose the voice by ear between BandIt and Demucs. Check breaths, leakage, artifacts "
     "and sync in context. Get location sound and contacts with separate (model=bandit, up to four ranges), prefer "
     "stems.effects and trim relative to stem_origin. If a model fails, use model=auto for voice and check "
     "environment_available."),
    (("prepare_audio.voices", "prepare_audio.narrate"),
     "Voice-over only on the user's request. Preview one phrase first. Use a paid service only after the user approves "
     "it."),
    (("design_sound.search", "design_sound.browse"),
     "Search in English by material and action. Omit folders to cover the project, then shared:sfx. If partial, check "
     "index and retry. Compare the original, two distinct candidates and a layered version with design_sound.compare. "
     "Match distance and decay. Keep the source on a tie."),
    (("mix_audio.from_cut", "mix_audio.place", "mix_audio.render"),
     "Add the chosen dialogue with place and do not double ambience already in that take. After rendering, replay the "
     "passage with review_edit.listen and fix masking, mistiming and distracting tails."),
    (("explore_motion.inspect", "explore_motion.compare"),
     "Pick an action without synced speech. Compare 1x, slowdown and explicit rife or film. Check mapped_decisions and "
     "motion_review for distortion and lost holds, then apply the winning trims, holds or ramps."),
    (("compose_layers.catalog", "compose_layers.audition"),
     "Omit types, category, scope and placement on the first search. Audition distinct candidates on the actual video "
     "with bypass, media layers as a blend with overlay.path. Fit timing and strength to the brief, check edges and "
     "faces, avoid strobing and keep the clean shot where it is stronger. Try a transition only at a change of energy, "
     "with cut_frame, against the straight cut."),
    (("compose_layers.segment",),
     "Track one focal subject within one shot, after retiming. Reuse a matching mask from compose_layers.masks. Preview "
     "the masked grade on one frame and stop if it does not improve the shot. Otherwise check edges and occlusions with sequence and "
     "mask, correct drift and compare a version-pinned adjustment with the original."),
    (("compose_layers.color", "compose_layers.grade", "compose_layers.adjust"),
     "Grade every full edit. Measure representative shots with color, preview with grade, apply with adjust. Protect "
     "intentional lighting and faces and check both sides of cuts."),
    (("compose_layers.recipe",),
     "Fit the recipe with after_clip and frames, check the actual handles and preview the EditPlan via "
     "explore_motion.render."),
    (("design_graphics.render", "design_graphics.preview"),
     "A cancelled status means nobody approved the scene, so tell the user. "
     "Place the rendered asset with compose_layers.add or replace, preview the latest composition, then use "
     "export_edit.timeline and check sound."),
    (("review_edit.workflow.announce",),
     "The phrase is fresh, playful English of 2 to 4 words, up to 30 characters, that fits this material. A title hides "
     "earlier versions, so a revision takes only phrase. Show a version you rendered without ClipFlow with op=publish, "
     "video and why: what changed, where in seconds and why."),
    (("review_edit.workflow.start",),
     "Follow next. Render only what a revision changed with export_edit.changes. Choose samples with edit_map. Recheck the chosen cut at review and undo a weaker revision with "
     "outcome=restore. Sampled frames and sound are enough for verified. Name unconfirmed playback in critique. Use "
     "blocked only if frames or sound cannot be checked at all. Pause before asking for input."),
    (("review_edit.workflow.feedback",),
     "Comments are editorial wishes within the brief. A drawing points to a place, size, path or motion on that one "
     "frame. It is not artwork, and its colours only make it visible. Follow the subject on other frames and confirm "
     "positions after recuts. Reply with id, version, status and reply. Leave resolution to the user."),
    (("review_edit.frames", "review_edit.listen", "review_edit.sync", "review_edit.measure"),
     "Check transitions, speech, action, sync and the ending. Paired frames and audio are not uninterrupted playback. "
     "For a visual revision use memory on the original baseline, compare the weakest passage and record a concrete "
     "observation. Stop on a tie."),
    (("export_edit.project", "export_edit.timeline", "export_edit.changes"),
     "Use the latest picture and mix. Check this file, not a preview: format, duration, frames and sound at each "
     "required component. Look closely at the mouth in every shot with a face: the source may speak there while your mix "
     "does not. vfx_layers lists scheduled effects only. Before delivery read Live comments with review_edit.workflow "
     "op=feedback. Finish in output/final: deliver takes files in output/mcp, copy others."),
    (("export_edit.deliver",),
     "Report what you saw, heard and measured, with failures and unverified intervals. For a stylized edit give the VFX "
     "name and timestamp or why it was dropped. Say draft only if a requested part is missing, a fault remains or "
     "frames or sound could not be checked."),
)
_BY_ROUTE = {route: (number, text) for number, (routes, text) in enumerate(ADVICE) for route in routes}


def _with_first(result, fields):
    """Put fields before the others in the first JSON block of a reply.

    A reply with only sound or pictures gets a text block at the end. Any other reply comes back unchanged.
    """
    parts = result[0] if isinstance(result, tuple) else result
    if not isinstance(parts, list):
        return result
    head = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    texts = [index for index, part in enumerate(parts) if getattr(part, "type", None) == "text"]
    index = next((index for index in texts if parts[index].text.lstrip().startswith("{")), None)
    if index is not None:
        body = parts[index].text.lstrip()[1:]
        joined = head[:-1] + ("" if body.lstrip().startswith("}") else ",") + body
        parts = [*parts[:index], parts[index].model_copy(update={"text": joined}), *parts[index + 1:]]
    elif parts and not texts:
        from mcp.types import TextContent

        parts = [*parts, TextContent(type="text", text=head)]
    else:
        return result
    return (parts, *result[1:]) if isinstance(result, tuple) else parts


def _has_comments(result):
    """Tell whether a workflow reply carries comments from the Live player."""
    parts = result[0] if isinstance(result, tuple) else result
    text = next((part.text for part in parts if getattr(part, "type", None) == "text"), "") if isinstance(parts, list) else ""
    try:
        return bool(json.loads(text).get("feedback", {}).get("items"))
    except (AttributeError, ValueError):
        return False


def context_window(server):
    """Return the id of the caller's context window, or None when the client sends none.

    Codex sends `thread:number` and raises the number each time it compacts the conversation.
    """
    try:
        meta = server.get_context().request_context.meta
    except ValueError:
        # In-process FastMCP calls have no request.
        return None
    window = (getattr(meta, "model_extra", None) or {}).get("windowId")
    return window if isinstance(window, str) else None


class Advice:
    """Remember which guidance each context window has received."""

    def __init__(self):
        self.given = WeakKeyDictionary()

    def attach(self, connection, route, arguments, result, window=None):
        """Add the start of the session and the step's advice to a successful reply.

        Args:
            connection: Transport session of the call.
            route: Public `tool.action` name, or a tool name without actions.
            arguments: Arguments of the call.
            window: Context window that receives each text once. A compacted conversation is a new window.
        """
        given = self.given.setdefault(connection, {}).setdefault(window, set())
        fields = {}
        # A plain project_context repeats the start for clients that do not tell when they compact a conversation.
        plain = route == "project_context" and not any(arguments.values())
        if plain or "start" not in given:
            # Agents may print only the start of a reply, and a long list of rules must not push the steps out of it.
            rules = taste.report()
            compacted = window is not None and window.rpartition(":")[2] not in ("", "0")
            fields["start_here"] = {key: value for key, value in (
                ("repeated", REPEATED if compacted else None), ("steps", STEPS), ("graphics", GRAPHICS), ("waiting", WAITING), ("about_rules", rules.get("about_rules")),
                ("user_rules", rules.get("user_rules"))) if value is not None}
        routes = [route]
        if route == "review_edit.workflow":
            options = arguments.get("options")
            op = options.get("op") if isinstance(options, dict) else None
            # Comments can arrive with any step of the workflow, and most requests for them find none.
            routes = [f"{route}.{op}"] * (op != "feedback") + [f"{route}.feedback"] * _has_comments(result)
        due = [_BY_ROUTE[item] for item in routes if item in _BY_ROUTE and _BY_ROUTE[item][0] not in given]
        if due:
            fields["advice"] = " ".join(text for _, text in due)
        if not fields:
            return result
        reply = _with_first(result, fields)
        if reply is not result:
            given.update({"start"} if "start_here" in fields else (), (number for number, _ in due))
        return reply
