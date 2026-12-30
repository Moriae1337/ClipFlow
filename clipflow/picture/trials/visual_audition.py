"""Compare visual treatments on matching frames from a shot or cut."""

from pathlib import Path
from subprocess import SubprocessError
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.visual_recipe import TimedRecipe
from clipflow.core.contracts.plan import PlanTransition
from clipflow.picture.effects.checks import draft_check
from clipflow.picture.effects.custom_recipes import Snapshot, detached_body
from clipflow.picture.effects.effect_recipes import expand_recipe
from clipflow.picture.effects.preview import (
    compare,
    jpeg,
    labelled,
    read_preview_frames,
    rgb,
)
from clipflow.picture.effects.python import python_trials as python_vfx
from clipflow.picture.overlays import assets as visual_assets
from clipflow.picture.overlays.overlay_timing import overlay_plan
from clipflow.picture.overlays.packages import audition_controls
from clipflow.picture.trials import visual_catalog
from clipflow.picture.trials.context import suggested_layer


def _movie(ws, rows, rate):
    """Write a silent comparison with the reference first, without changing project state."""
    import av

    path = ws.create_run("vfx-" + uuid4().hex) / "comparison.mp4"
    with av.open(str(path), "w") as out:
        track = out.add_stream("libx264", rate=rate)
        track.options = {"preset": "veryfast", "crf": "17"}
        track.pix_fmt = "yuv420p"
        for columns in zip(*rows):
            panel = np.vstack(columns)
            if not track.codec_context.is_open:
                track.height, track.width = panel.shape[:2]
            out.mux(track.encode(av.VideoFrame.from_ndarray(panel, format="rgb24")))
        out.mux(track.encode())
    return path.relative_to(ws.root).as_posix()


def _fit(alignment, cut, frames):
    """Limit a transition to visible frames without moving the requested cut."""
    if alignment == "start":
        return frames - cut
    if alignment == "end":
        return cut
    # A centered odd transition uses one extra frame on its incoming side.
    return min(2 * cut + 1, 2 * (frames - cut))


def _blend(ws, start, source, rate, card, overlay, *, preview_path=None, effects=None):
    """Use the same overlay sampling and opacity as Python scripts."""
    if overlay is None:
        raise ValueError(
            "Blend candidates need overlay with path and optional source_start_seconds and opacity."
        )
    path = preview_path or visual_assets.materialize(ws, overlay.path)
    n = len(source)
    height, width = source[0].shape[:2]
    reference = overlay.path if preview_path else path.relative_to(ws.root).as_posix()
    position, reader = overlay_plan(path, rate, width, height, start, n, card.title, overlay, effects)
    with reader as (process, warnings):
        output = [rgb(process(frame[..., :3], i)) for i, frame in enumerate(source)]
    settings = dict(
        start_frame=start,
        duration_frames=n,
        blend_mode=card.title,
        path=reference,
        source_start_seconds=position,
        opacity=overlay.opacity,
    )
    if effects is not None:
        settings["effects"] = effects.model_dump(mode="json", exclude_unset=True)
    return output, dict(
        id=card.key,
        route="blend",
        python="EditSources.overlay",
        start_frame=start,
        frames=n,
        settings=settings,
        warnings=warnings,
    )


def _suggested_rows(ws, start, source, treated, rate, card, overlay):
    """Read optional media without importing it or changing the project."""
    path = ws.visual_asset(overlay.path)
    with TemporaryDirectory() as temp:
        if path.suffix.lower() in {".jpg", ".jpeg", ".webp"}:
            converted = Path(temp) / "sample.png"
            visual_assets.still(path).save(converted)
            path = converted
        layer, item = _blend(ws, start, source, rate, card, overlay, preview_path=path)
        both, _ = _blend(ws, start, treated, rate, card, overlay, preview_path=path)
    return layer, item, both


def _draft(candidate, rate):
    """Validate a self-contained draft without allocating a recipe ID or writing a snapshot."""
    if "recipe" in candidate:
        if candidate.keys() - {"recipe", "frames"} or "frames" not in candidate:
            raise ValueError("Use recipe with frames.")
        raw = candidate["recipe"]
        if not isinstance(raw, dict) or "duration_frames" in raw:
            raise ValueError("Supply the recipe body with frames outside it.")
        raw = dict(raw, duration_frames=candidate["frames"])
    elif "transition" in candidate:
        if candidate.keys() - {"transition"}:
            raise ValueError("Use transition alone.")
        raw = candidate["transition"]
    else:
        raw = candidate
    if not isinstance(raw, dict):
        raise ValueError("Expected a transition object.")
    step = PlanTransition.model_validate({"after_clip": 0, **raw})
    return Snapshot(name="Draft", fps=max(1, round(rate)), transition=detached_body(step))


def _expand_draft(snapshot, candidate, count, *, shot=False):
    """Use the same timing as a persisted recipe."""
    timed = TimedRecipe.model_validate(snapshot.transition)
    if shot and not timed.standalone:
        raise ValueError("Transitions need cut_frame on the absolute video clock.")
    body = expand_recipe(timed, count, None if shot else 0, shot, snapshot.fps, {})
    if shot:
        return body["stack"], {}
    return candidate, body


def _adaptive_rows(ws, start, source, rate, cards, rows, items, original, options, grants):
    """Append a revised baseline and a fitted layer with replayable settings."""
    from clipflow.picture.trials.adaptive import placement, render_variant
    from clipflow.picture.trials.context import BlendSource

    trial = next(item for item in items if item["route"] == "blend")
    settings = trial["settings"]
    effects = placement(source, options)
    layer = BlendSource(path=original, opacity=settings["opacity"],
                        source_start_seconds=settings["source_start_seconds"])
    result = dict(path=original, status="placement_only")
    if options.parameters:
        try:
            revision = render_variant(ws, original, options.parameters, grants)
        except (OSError, ValueError, RuntimeError, SubprocessError) as exc:
            result["reason"] = str(exc)[:240]
        else:
            result.update(status=revision["status"], media=revision["media"])
            layer = layer.model_copy(update={"path": revision["media"]})
    variants = [("Fitted", effects)]
    if result["status"] == "rendered":
        variants.insert(0, ("Revised", None))
    for label, stack in variants:
        output, item = _blend(
            ws, start, source, rate, cards[trial["id"]], layer,
            preview_path=ws.visual_asset(original) if layer.path == original else None, effects=stack,
        )
        item["id"] = label + " " + trial["id"]
        rows.append(output)
        items.append(item)
    result["fitted_item"] = len(items)
    result["sdk"] = items[-1]["settings"]
    return result


def _check_pairing(candidates, combine, overlay):
    """Require an overlay exactly where a blend candidate can use it."""
    if combine and (
        len(candidates) != 2 or overlay is None
        or not isinstance(candidates[1], str) or not candidates[1].startswith("blend:")
        or (isinstance(candidates[0], str) and candidates[0].startswith("blend:"))
    ):
        raise ValueError("For combine use [one VFX, one blend: mode] and overlay.path.")
    if overlay is not None and not any(isinstance(k, str) and k.startswith("blend:") for k in candidates):
        raise ValueError("Use overlay with at least one blend: candidate.")


class _Audition:
    """Rows of matching frames: the untouched shot first, then one row per item."""

    def __init__(self, ws, video, start_frame, frames, cut, overlay, cards):
        self.ws, self.video, self.start, self.frames, self.cut = ws, video, start_frame, frames, cut
        self.overlay = overlay
        self.cards = {c.key: c for c in cards}
        self.items, self.drafts = [], {}

    def read(self):
        self.source, self.rate = read_preview_frames(
            self.ws.video(self.video, allow_generated=True), self.start, self.frames)
        self.rows = [[rgb(f) for f in self.source]]

    def add(self, row, item):
        self.rows.append(row)
        self.items.append(item)

    def blend(self, source, card, overlay):
        return _blend(self.ws, self.start, source, self.rate, card, overlay)

    def blend_pinned(self, treated, card):
        """Reuse the second candidate's file and in-point for the combined row."""
        settings = self.items[1]["settings"]
        layer = self.overlay.model_copy(update={
            "path": settings["path"],
            "source_start_seconds": settings["source_start_seconds"],
        })
        return self.blend(treated, card, layer)

    def add_candidate(self, index, key, treated, include_draft_settings):
        """Render one candidate into its own row.

        Args:
            treated: Float frames that also receive this treatment, so a layer can go above it, or `None`.
        """
        if isinstance(key, dict) and "python_id" in key:
            return self._add_python(key, treated)
        if not isinstance(key, dict):
            card = self._card(key)
            if card.route == "blend":
                return self.add(*self.blend(self.source, card, self.overlay))
        draft, count, expand = self._treatment(key)
        config, body = expand(count)
        if draft is not None:
            item = dict(id=f"draft-{index}", route="transition" if body else "stack")
        elif isinstance(key, dict):
            item = dict(id=f"stack-{index}", route="stack")
        else:
            item = dict(id=key, route="stack" if card.at_cut and "transition" not in body else card.route)
        if "transition" in body:
            count, config, body = self._fit_at_cut(item, count, config, body, expand)
        output = self.rows[0].copy()
        for local, _, result in compare(config, body, count, self.source, self.cut, workspace=self.ws, fps=self.rate):
            output[local] = rgb(result)
            if treated is not None:
                treated[local] = result.copy()
        item.update(start_frame=self.start + local - count + 1, frames=count)
        if draft is not None:
            self.drafts[index] = draft
        if draft is None or not body or include_draft_settings:
            item["settings"] = config
        self.add(output, item)

    def _add_python(self, key, treated):
        effect = key["python_id"]
        card = self.cards.get(effect) if isinstance(effect, str) else None
        if card is None or card.route != "python":
            raise ValueError("Unknown Python VFX revision.")
        row = python_vfx.prepared_frames(self.ws, card, key, self.start, self.source, self.rate)
        if treated is not None:
            treated[:] = [frame.astype(np.float32) / 255 for frame in row]
        self.add(row, dict(id=effect, route="python", start_frame=self.start, frames=self.frames, settings=key))

    def _card(self, key):
        if key not in self.cards:
            raise ValueError(f"Unknown VFX ID {key}. Browse catalog first.")
        return self.cards[key]

    def _treatment(self, key):
        """Return a candidate's draft, its length, and how to expand it to settings and body for any length."""
        shot = self.cut is None
        if isinstance(key, dict) and ("duration_frames" in key or "transition" in key or "recipe" in key):
            draft = _draft(key, self.rate)
            return (draft, min(self.frames, draft.transition["duration_frames"]),
                    lambda count: _expand_draft(draft, key, count, shot=shot))
        if isinstance(key, dict):
            stack = EffectStack.model_validate(key)
            if not stack.effects:
                raise ValueError("Supply at least one effect.")
            return None, self.frames, lambda count: (stack.model_dump(mode="json", exclude_unset=True), {})
        card = self.cards[key]
        if card.route == "python":
            return None, self.frames, lambda count: (dict(effects=[dict(kind="python", id=key)]), {})
        return (None, min(self.frames, card.frames or self.frames),
                lambda count: visual_catalog.expand_card(self.ws, card, count, shot=shot))

    def _fit_at_cut(self, item, count, config, body, expand):
        """Shorten a transition to the frames around the cut and say so in `item`."""
        if self.cut is None:
            raise ValueError("Transitions need cut_frame on the absolute video clock.")
        available = _fit(body["transition"]["alignment"], self.cut, self.frames)
        if available < 3:
            raise ValueError("Include at least three usable transition frames. Center cut_frame in a wider preview.")
        if available < count:
            count = available
            config, body = expand(count)
        if count < self.frames:
            item["fitted_to_frames"] = count
        item["required_at_cut"] = body["required_at_cut"]
        item["preview_handles"] = "hold" if body["transition"]["mode"] == "over" else "none"
        item["timing_warnings"] = body.get("timing_warnings", [])
        return count, config, body

    def add_suggested(self, blend_id, suggested, treated):
        """Try the catalog's matching layer alone and above the treatment.

        Returns:
            What happened to the suggestion, and the combined frames with their layer when it worked.
        """
        automatic = dict(path=suggested.path, status="unavailable")
        card = self.cards[blend_id]
        try:
            if self.overlay is None:
                row, layer, output = _suggested_rows(
                    self.ws, self.start, self.source, treated, self.rate, card, suggested
                )
                self.add(row, layer)
            else:
                output, layer = self.blend_pinned(treated, card)
        except (OSError, ValueError, RuntimeError, SubprocessError, Image.DecompressionBombError):
            automatic["reason"] = "Check availability, decoding and duration of the suggested file."
            return automatic, None
        automatic["status"] = "compared"
        automatic.update(audition_controls(self.ws, suggested.path))
        return automatic, (output, layer)

    def mark_editable(self):
        """Attach the overlay's editable controls to the first blend item."""
        details = audition_controls(self.ws, self.overlay.path)
        item = next((item for item in self.items if item.get("route") == "blend"), None)
        if details and item is not None:
            item["editable_layer"] = dict(path=self.overlay.path, **details)

    def add_combination(self, selected, output, layer):
        self.add(output, dict(
            id=f"{self.items[selected - 1]['id']} + {layer['id']}", route="combination",
            start_frame=self.start, frames=self.frames, components=[selected, len(self.items)],
            order=f"Apply treatment {selected} to the base, then add layer {len(self.items)} above it.",
        ))

    def adapt(self, automatic, options, visible, grants):
        """Add rows with the layer fitted to the shot when asked, or when its title is editable."""
        matched = automatic if automatic and automatic["status"] == "compared" else None
        path = matched["path"] if matched else self.overlay.path if self.overlay else None
        details = matched or next((item["editable_layer"] for item in self.items if "editable_layer" in item), {})
        if options is not None and not path:
            raise ValueError("Adaptation requires an overlay or a matching catalog layer.")
        if options is None and not (details.get("editable") in ("blender", "hyperframes") and visible):
            return None
        from clipflow.picture.trials.adaptive import Adaptation

        return _adaptive_rows(self.ws, self.start, self.source, self.rate, self.cards, self.rows,
                              self.items, path, options or Adaptation(), grants)

    def compare_drafts(self):
        """Note drafts that repeat a saved recipe or look like an earlier draft."""
        memo = {}
        for index, draft in self.drafts.items():
            item = self.items[index - 1]
            item["duplicate_check"] = draft_check(self.ws, draft, memo)
            # Compare every rendered frame, including instants omitted from the contact sheet.
            for prior in self.drafts:
                if prior >= index:
                    break
                error = max(int(np.abs(a.astype("i2") - b).max()) for a, b in zip(self.rows[prior], self.rows[index]))
                item.setdefault("preview_max_error", {})[self.items[prior - 1]["id"]] = error

    def sample(self):
        """Measure each row's change from the untouched shot and pick the frames worth showing."""
        deltas = np.array(
            [[np.abs(f.astype("f") - src).mean() for src, f in zip(self.rows[0], row)] for row in self.rows[1:]]
        )
        for item, diff in zip(self.items, deltas):
            item["max_rgb_delta"] = round(float(max(diff)), 2)
        return sorted({0, self.frames - 1, *[int(i) for i in deltas.argmax(axis=1)]})

    def sheet(self, samples):
        labels = ["Bypass"] + [f"{i}  {r['id'][:32]}" for i, r in enumerate(self.items, 1)]
        return jpeg(np.vstack([labelled(label, [row[i] for i in samples]) for label, row in zip(labels, self.rows)]))


def audition(
    ws,
    video,
    start_frame,
    duration_frames,
    candidates,
    cut_frame=None,
    images=True,
    movie=False,
    overlay=None,
    include_draft_settings=False,
    combine=None,
    context=None,
    adapt=None,
    grants=(),
    intent=None,
):
    """Compare one to three treatments on matching frames, leaving the baseline untouched."""
    if intent is not None:
        cards, candidates = visual_catalog.shot_candidates(ws, intent)
    suggestion = suggested_layer(context, candidates, combine, cut_frame, images, movie, overlay)
    n = duration_frames
    if cut_frame is not None and not start_frame < cut_frame < start_frame + n:
        raise ValueError("cut_frame must lie strictly inside the preview.")
    trial = _Audition(ws, video, start_frame, n, None if cut_frame is None else cut_frame - start_frame,
                      overlay, cards if intent is not None else visual_catalog.cards(ws))
    _check_pairing(candidates, combine, overlay)
    trial.read()
    selected = suggestion[0] if suggestion else 1
    treated = list(trial.source) if combine or suggestion else None
    for index, key in enumerate(candidates, 1):
        trial.add_candidate(index, key, treated if index == selected else None, include_draft_settings)

    automatic = together = None
    if suggestion:
        automatic, together = trial.add_suggested(*suggestion[1:], treated)
    elif overlay is not None:
        trial.mark_editable()
    if combine:
        # Match the sampled timing of row one, including bypass outside a fitted effect.
        together = trial.blend_pinned(treated, trial.cards[candidates[1]])
    if together:
        trial.add_combination(selected, *together)
    adaptive = trial.adapt(automatic, adapt, images or movie, grants)
    trial.compare_drafts()
    samples = trial.sample()
    return dict(
        **({"automatic_layer": automatic} if automatic else {}),
        **({"adaptation": adaptive} if adaptive else {}),
        video=video,
        start_frame=start_frame,
        frames=n,
        fps=float(trial.rate),
        items=trial.items,
        sample_frames=[start_frame + i for i in samples],
        sheets=[trial.sheet(samples)] if images else [],
        comparison=_movie(ws, trial.rows, trial.rate) if movie else None,
        note="Silent scaled previews, bypass first. Over transitions hold unseen handles. Check actual handles and replace after_clip=0 at placement. No changes applied.",
    )
