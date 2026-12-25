"""Discover Python VFX as data and compare explicitly prepared SDK trials."""

import inspect
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np

from clipflow.core.contracts.effects.custom_vfx import VFXContext, VFXParams
from clipflow.core.contracts.effects.visual_recipe import VFXUsage
from clipflow.core.files import digest_json
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.preview import H, W, labelled, read_preview_frames, rgb
from clipflow.picture.effects.python.python_effect import check_custom_vfx, render_custom_frame
from clipflow.picture.effects.python.python_library import CustomVFXLibrary, canonical_source
from clipflow.picture.effects.search.effect_search import Card


def packages(ws):
    """Prefer the local copy of a revision and preserve different versions of one slug."""
    library = CustomVFXLibrary(ws.root)
    cards = {}
    invalid = 0
    for personal in (False, True):
        for slug in library.list_packages(personal=personal):
            try:
                row = library.metadata(slug, personal=personal)
            except (ValueError, OSError):
                invalid += 1
                continue
            key = "python:" + row["revision"]
            if key not in cards:
                cards[key] = Card(
                    key,
                    "custom",
                    "python",
                    row["name"],
                    revision=row["revision"],
                    description=row["description"],
                    tags=tuple(row["tags"]),
                    usage=VFXUsage(engine="python", placements=("shot", "transition")),
                    scope="personal" if personal else "project",
                    slug=slug,
                )
    return cards, invalid


def demo(ws, card):
    """Show two samples from the stored demo, never label them as a clean comparison."""
    import av
    import cv2

    data = CustomVFXLibrary(ws.root).preview(card.slug, card.revision, personal=card.scope == "personal")
    with av.open(BytesIO(data), format="mp4") as movie:
        stream = movie.streams.video[0]
        target = min(59, stream.frames // 2 if stream.frames else 12)
        samples = []
        for i, frame in enumerate(movie.decode(stream)):
            if i == 0 or i == target:
                scale = min(W / frame.width, H / frame.height)
                w, h = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
                image = frame.reformat(width=w, height=h, format="rgb24").to_ndarray()
                x, y = (W - w) // 2, (H - h) // 2
                samples.append(cv2.copyMakeBorder(image, y, H - h - y, x, W - w - x, cv2.BORDER_CONSTANT))
            if i >= target:
                break
    if not samples:
        raise ValueError("Empty package preview.")
    return labelled("Demo / " + card.slug[:32], [samples[0], samples[-1]])


def _trial_numbers(value):
    """Normalize exact JSON integers for clients that drop the decimal in 1.0."""
    if isinstance(value, dict):
        return {key: _trial_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_trial_numbers(item) for item in value]
    # Keep booleans distinct and never round large integer seeds through a float.
    if type(value) is int and abs(value) < 2**53:
        return float(value)
    if type(value) is float and value == 0:
        return 0.0
    return value


def _signature(effect_id, start, source, rate, params):
    header = dict(effect=effect_id, start=start, shape=source[0].shape, rate=str(rate), params=params)
    check = sha256(digest_json(header).encode())
    for frame in source:
        check.update(frame.tobytes())
    return check


def trusted_source(ws, effect_id, render):
    """Match the supplied Python function file to a verified package without loading code."""
    card = packages(ws)[0].get(effect_id)
    if card is None:
        raise ValueError("Unknown Python VFX revision.")
    stored = CustomVFXLibrary(ws.root).verified_source(
        card.slug, card.revision, personal=card.scope == "personal"
    )
    module = inspect.getsourcefile(render) if inspect.isfunction(render) else None
    code = Path(module).read_bytes() if module else b""
    if not module or render.__name__ != "render" or canonical_source(code) != canonical_source(stored):
        raise ValueError("Use the trusted render function from the selected source revision.")
    return code


def prepare_python_trial(workspace, effect_id, render, params, *, video, start_frame, duration_frames):
    """Run an explicitly supplied trusted callable and return an audition candidate.

    The package file is never imported here. Source matching is a consistency
    check on the caller's module file, not a sandbox or proof of authorship.
    """
    if (
        type(start_frame) is not int
        or start_frame < 0
        or type(duration_frames) is not int
        or not 3 <= duration_frames <= 60
    ):
        raise ValueError("Use a nonnegative start and 3 to 60 frames.")
    ws = Workspace(Path(workspace))
    trusted_source(ws, effect_id, render)
    source, rate = read_preview_frames(ws.video(video, allow_generated=True), start_frame, duration_frames)
    height, width = source[0].shape[:2]
    if not isinstance(params, VFXParams):
        raise TypeError("Expected VFXParams.")
    settings = params.model_dump(mode="json")
    check = _signature(effect_id, start_frame, source, rate, _trial_numbers(settings))
    frames = []
    for i, image in enumerate(source):
        ctx = VFXContext(width=width, height=height, fps=float(rate), frame=i, frame_count=duration_frames)
        if i == 0:
            result = check_custom_vfx(render, image, ctx, params)
        else:
            result = render_custom_frame(render, image, ctx, params)
        frames.append(rgb(result))
    trial = uuid4().hex
    data = np.stack(frames).tobytes()
    check.update(data)
    (ws.create_run("python-vfx-" + trial) / "trial.rgb").write_bytes(data)
    return dict(python_id=effect_id, trial=trial, params=settings, checksum=check.hexdigest())


def prepared_frames(ws, card, candidate, start, source, rate):
    """Reject stale frames, mismatched inputs and damaged trial pixels before comparison."""
    token = candidate.get("trial")
    if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
        raise ValueError("Supply a prepared Python trial.")
    record = CustomVFXLibrary(ws.root).inspect(card.slug, personal=card.scope == "personal")
    if record["revision"] != card.revision:
        raise ValueError("Python VFX revision changed.")
    path = ws.root / "output" / "mcp" / ("python-vfx-" + token) / "trial.rgb"
    shape = (len(source), *source[0].shape[:2], 3)
    if ws.contained(path) != path or not path.is_file() or path.stat().st_size != np.prod(shape):
        raise ValueError("Missing or incompatible Python trial.")
    data = path.read_bytes()
    params = candidate.get("params")
    # Older trials signed the original typed settings. Accept their exact digest too.
    for settings in (_trial_numbers(params), params):
        check = _signature(card.key, start, source, rate, settings)
        check.update(data)
        if check.hexdigest() == candidate.get("checksum"):
            return np.frombuffer(data, dtype=np.uint8).reshape(shape)
    raise ValueError("Python trial changed or belongs to a different preview. Prepare it again.")
