"""Round-trip a single ClipFlow stack as named OpenTimelineIO Effect metadata."""

from __future__ import annotations

from math import isclose

from clipflow.animation.model import Animation, Effect


def _item(schema: str, name: str, **fields) -> dict:
    return {"OTIO_SCHEMA": schema, "name": name, "enabled": True, "metadata": {},
            "markers": [], "effects": [], "source_range": None, **fields}


def timeline(plan: Animation, media_uri: str, audio: bool = False) -> dict:
    """Expose each effect independently without claiming a host implementation."""
    rate = float(plan.rate.fps)
    header = plan.model_dump(mode="json", exclude={"effects"}, exclude_none=True)
    header["effect_count"] = len(plan.effects)
    header["audio"] = audio
    header["media_uri"] = media_uri
    span = {"OTIO_SCHEMA": "TimeRange.1",
            "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": plan.source_start * rate, "rate": rate},
            "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": plan.frames, "rate": rate}}
    effects = [{"OTIO_SCHEMA": "Effect.1", "name": e.id, "enabled": e.enabled,
                "effect_name": "ClipFlow." + e.kind,
                "metadata": {"ClipFlow": e.model_dump(mode="json", exclude={"enabled"}, exclude_none=True)}}
               for e in plan.effects]
    tracks = []
    for kind in (["Video", "Audio"] if audio else ["Video"]):
        ref = {"OTIO_SCHEMA": "ExternalReference.1", "target_url": media_uri, "metadata": {},
               "name": "", "available_range": None, "available_image_bounds": None}
        clip = _item("Clip.2", plan.video, source_range=span, effects=effects if kind == "Video" else [],
                     active_media_reference_key="DEFAULT_MEDIA", media_references={"DEFAULT_MEDIA": ref})
        tracks.append(_item("Track.1", kind, kind=kind, children=[clip]))
    return {"OTIO_SCHEMA": "Timeline.1", "metadata": {"ClipFlow": header}, "name": "ClipFlow",
            "global_start_time": None, "tracks": _item("Stack.1", "tracks", children=tracks)}


def read_timeline(data: dict) -> Animation:
    """Reject structural edits outside the single-stack import contract."""
    try:
        return _read(data)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Expected ClipFlow OTIO with intact metadata and tracks.") from exc


def _read(data: dict) -> Animation:
    if data["OTIO_SCHEMA"] != "Timeline.1" or data.get("global_start_time") is not None:
        raise ValueError("Expected a zero-origin OTIO Timeline.1.")
    header = dict(data["metadata"]["ClipFlow"])
    count = header.pop("effect_count")
    has_audio = header.pop("audio")
    uri = header.pop("media_uri")
    plan = Animation.model_validate(header)
    root = data["tracks"]
    kinds = ["Video", "Audio"] if has_audio else ["Video"]
    if root["OTIO_SCHEMA"] != "Stack.1" or [t["kind"] for t in root["children"]] != kinds:
        raise ValueError("Unexpected OTIO track layout.")
    effects = []
    for track in root["children"]:
        if track["OTIO_SCHEMA"] != "Track.1" or len(track["children"]) != 1:
            raise ValueError("Expected one clip per track.")
        clip = track["children"][0]
        if clip["OTIO_SCHEMA"] != "Clip.2" or any(not item["enabled"] for item in (root, track, clip)):
            raise ValueError("Unsupported OTIO clip or disabled track.")
        if any(item["effects"] or item["source_range"] for item in (root, track)):
            raise ValueError("Unexpected parent effect or trim.")
        reference = clip["media_references"][clip["active_media_reference_key"]]
        if reference["target_url"] != uri:
            raise ValueError("Source changed. Relink explicitly in the workspace.")
        for field, expected in (("start_time", plan.source_start * float(plan.rate.fps)), ("duration", plan.frames)):
            time = clip["source_range"][field]
            if not (isclose(time["value"], expected, abs_tol=1e-8, rel_tol=0)
                    and isclose(time["rate"], float(plan.rate.fps), abs_tol=1e-9, rel_tol=0)):
                raise ValueError("OTIO rate or trim changed. Rebind before importing.")
        if track["kind"] == "Audio" and clip["effects"]:
            raise ValueError("Unexpected audio effects.")
        for entry in clip["effects"]:
            e = Effect.model_validate({**entry["metadata"]["ClipFlow"], "enabled": entry["enabled"]})
            if entry["OTIO_SCHEMA"] != "Effect.1" or entry["effect_name"] != "ClipFlow." + e.kind:
                raise ValueError(f"Unexpected OTIO effect for {e.id}.")
            effects.append(e)
    if len(effects) != count:
        raise ValueError("OTIO dropped or added effects.")
    return Animation.model_validate({**header, "effects": effects})
