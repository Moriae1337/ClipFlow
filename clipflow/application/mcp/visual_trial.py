"""Share visual trial selection between the compact server and Python edits."""

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.contracts.scalar_curve import ScalarCurve


class BlendSource(BaseModel):
    """Upper image or video layer. Use the same path with another in-point to blend two shots."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str = Field(min_length=1)
    source_start_seconds: float = Field(default=0.0, ge=0)
    peak_frame: StrictInt | None = Field(default=None, ge=0)
    opacity: float | ScalarCurve = 0.5


def supports_layer_trial(item):
    """Allow stacks and recipes that the shot renderer can resolve from a single clip."""
    return (
        item["route"] in ("stack", "recipe", "transition")
        and "shot" in item["placements"]
        and set(item["requires"]) <= {"frame", "frame_history"}
    )


def trial_context(page):
    """Keep the compatible treatment IDs and first layer from one catalog response."""
    if not page.get("layer_trials"):
        return None
    matches = frozenset(item["id"] for item in page["items"] if supports_layer_trial(item))
    return matches, page["layer_trials"][0]


def suggested_layer(context, candidates, combine, cut_frame, images, movie, overlay):
    """Select at most one optional pairing, preserving the requested order."""
    suggestion = None
    if (
        combine is None
        and cut_frame is None
        and (images or movie)
        and context
        and all(isinstance(key, str) for key in candidates)
    ):
        trial = context[1]
        match = next((i for i, key in enumerate(candidates, 1) if key in context[0]), None)
        if match and overlay is None:
            suggestion = (match, trial["candidates"][1], BlendSource(**trial["overlay"]))
        elif (
            match == 1 and len(candidates) == 2
            and overlay is not None
            and overlay.path == trial["overlay"]["path"]
            and candidates[1].startswith("blend:")
        ):
            suggestion = (match, candidates[1], overlay)
    return suggestion
