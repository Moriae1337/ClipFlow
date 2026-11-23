"""Reuse source-bound safe spans; native inspection remains authoritative on misses."""

import hashlib
import json
import marshal
import math
import platform
from pathlib import Path

from clipflow.catalog.cache import source_signature
from clipflow.catalog.payloads import payload_identity
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.scenes.refinement.inspection import resolve_scene_workers


def _code_identity(function):
    """Hash executing bytecode, including decorator chains, rather than files edited on disk."""
    chain = []
    while function is not None:
        chain.append(
            dict(
                code=hashlib.sha256(marshal.dumps(function.__code__)).hexdigest(),
                defaults=repr(function.__defaults__),
                kwdefaults=repr(function.__kwdefaults__),
                settings={
                    name: function.__globals__[name]
                    for name in function.__code__.co_names
                    if name.isupper()
                    and name in function.__globals__
                    and type(function.__globals__[name]) in (int, float, bool, str, tuple)
                },
            )
        )
        function = getattr(function, "__wrapped__", None)
    return payload_identity(chain)


def inspection_recipe():
    """Bind cached measurements to the loaded algorithms, settings and native build."""
    import cv2
    import numpy as np

    from clipflow.scenes.adapters import inspection as adapter
    from clipflow.scenes.refinement import engine
    from clipflow.scenes.refinement import inspection as refinement

    functions = [
        adapter.is_persistent_cut,
        adapter.guarded_source_spans,
        refinement.trimmed_source_spans,
        refinement._inspect_visual_sources,
        engine.prepare_selected_shots,
        _spans,
        _path,
        _code_identity,
        inspect_cached_sources,
        inspection_recipe,
    ]
    classes = (
        adapter.SelectedSceneInspector,
        adapter.SceneEdgeRefiner,
        adapter.MotionProfileBuilder,
        engine.SelectedShotRefiner,
    )
    for cls in classes:
        functions.extend(getattr(cls, name) for name in vars(cls) if hasattr(getattr(cls, name), "__code__"))
    return dict(
        format=1,
        python=platform.python_version(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        build=hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
        cpu_features=cv2.getCPUFeaturesLine(),
        settings={name: value for name, value in vars(adapter).items() if name.isupper()},
        implementation={f"{f.__module__}.{f.__qualname__}": _code_identity(f) for f in functions},
    )


def _spans(value, candidate):
    if not isinstance(value, list) or len(value) > 4096:
        raise ValueError("Invalid inspection span count")
    result, previous = [], candidate.source_start
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Invalid inspection span")
        start, end = pair
        if (
            any(type(v) not in (int, float) or (type(v) is float and not math.isfinite(v)) for v in pair)
            or not previous <= start < end <= candidate.source_end
        ):
            raise ValueError("Inspection spans are outside their source window or overlap")
        result.append((start, end))
        previous = end
    return result


def _path(root, key):
    namespace = root / "library-inspections"
    path = namespace / f"{key}.json"
    if namespace.resolve() != namespace or path.is_symlink() or path.resolve().parent != namespace:
        raise ValueError("Inspection cache path must not traverse symbolic links")
    return path


def inspect_cached_sources(
    candidates, source_ids, signatures, root, *, scene_workers, inspect, refresh=False
):
    """Call the existing parallel inspector only for misses, preserving candidate IDs.

    Signatures must have been captured around successful full-source hashing in
    this generation. They are mutation guards, not a replacement for content identity.
    Concurrent drafts may duplicate a miss; atomic publication avoids partial JSON.
    """
    root = Path(root).resolve()
    paths = {candidate.file_path for candidate in candidates}

    def verify_sources():
        for path in paths:
            if source_signature(path) != signatures[path]:
                raise ValueError("Source changed during cached scene inspection")

    verify_sources()
    recipe_id = payload_identity(inspection_recipe())
    metrics = dict(
        cache_hits=0,
        cache_misses=0,
        cache_invalid=0,
        cache_writes=0,
        cache_warnings=[],
        refresh=refresh,
        recipe_id=recipe_id,
        workers=0,
    )
    identities, spans, pending = {}, {}, []
    for index, candidate in enumerate(candidates):
        identity = dict(
            format=1,
            source_id=source_ids[index],
            source_range=[candidate.source_start, candidate.source_end],
            recipe_id=recipe_id,
        )
        identities[index] = identity
        if not refresh:
            try:
                path = _path(root, payload_identity(identity))
                with path.open("rb") as source:
                    raw = source.read(128 * 1024 + 1)
                if len(raw) > 128 * 1024:
                    raise ValueError("Inspection cache exceeds 128 KiB")
                saved = json.loads(raw)
                if (
                    set(saved) != {"identity", "spans", "sha256"}
                    or saved["identity"] != identity
                    or payload_identity({k: saved[k] for k in ("identity", "spans")}) != saved["sha256"]
                ):
                    raise ValueError("Inspection cache identity or checksum mismatch")
                spans[str(index)] = _spans(saved["spans"], candidate)
                metrics["cache_hits"] += 1
                continue
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
                metrics["cache_invalid"] += 1
                metrics["cache_warnings"].append(str(error))
        pending.append(index)
    metrics["cache_misses"] = len(pending)
    workers = resolve_scene_workers(len(pending), scene_workers) if pending else 0
    metrics["workers"] = workers
    fresh, errors = inspect(pending, candidates, scene_workers=workers) if pending else ({}, {})
    spans.update(fresh)
    # Verify all inputs before publishing any fresh cache entry.
    verify_sources()
    for index in pending:
        if index in errors or str(index) not in fresh:
            continue
        try:
            valid = _spans(fresh[str(index)], candidates[index])
            value = dict(identity=identities[index], spans=valid)
            value["sha256"] = payload_identity(value)
            if (
                len(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"))
                > 128 * 1024
            ):
                raise ValueError("Inspection cache exceeds 128 KiB")
            path = _path(root, payload_identity(identities[index]))
            write_json_atomic(path, value, ensure_ascii=False)
            metrics["cache_writes"] += 1
        except (OSError, ValueError, TypeError) as error:
            # A broken or read-only cache must not discard valid measured evidence.
            metrics["cache_warnings"].append(str(error))
    return spans, errors, metrics


def cached_safe_spans(candidates, source_id, catalog_root, *, scene_workers, inspect):
    """Measure safe spans of one source's candidates, reusing earlier inspections.

    :param inspect: The caller's strict ``inspect_visual_sources``; only cache misses reach it and
        its first failure raises. Call this right after the source fingerprint was checked,
        since the mutation guards are captured here.
    """
    signatures = {path: source_signature(path) for path in {c.file_path for c in candidates}}
    spans, _, _ = inspect_cached_sources(
        candidates, [source_id] * len(candidates), signatures, catalog_root, scene_workers=scene_workers,
        # The caller's own worker request, as before; its inspector bounds it by the scene count.
        inspect=lambda ids, shots, **_: (inspect(ids, shots, scene_workers=scene_workers), {}),
    )
    return spans
