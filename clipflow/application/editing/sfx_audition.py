"""Compare alternate effects on one immutable section of an existing mix."""

from uuid import uuid4

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from clipflow.application.editing.audio_review import _bounds
from clipflow.application.editing.audio_timeline import _media, mix_audio
from clipflow.application.editing.sfx_recipes import _portable, source_record
from clipflow.contracts.audio_timeline import AudioTimeline
from clipflow.contracts.sfx_recipe import SfxVariant, SpeechRange
from clipflow.infrastructure.json_io import write_json_atomic
from clipflow.rendering.audio_review import decode_window
from clipflow.rendering.sfx import RATE


def _power(pcm, block):
    """Return mean stereo power for successive blocks including a short last block."""
    starts = np.arange(0, len(pcm), block)
    energy = np.square(pcm, dtype=np.float64).mean(axis=1)
    return np.add.reduceat(energy, starts) / np.diff(np.append(starts, len(pcm)))


def _risks(original, mix, report, first, anchor, speech):
    """Measure changes in context. None of these flags determines the preferred take."""
    added = mix - original
    flags = list(report.get("warnings", []))
    if any(e["trimmed"] or e["source_short"] for e in report["events"]):
        flags.append("truncated_event")
    if report["premaster_over_fs"] or (report["peak_dbtp"] is not None and report["peak_dbtp"] >= 0):
        flags.append("overload")
    if np.max(abs(added)) < 1e-6:
        return dict(flags=flags + ["no_audible_change"], peak_offset_ms=None, speech_checks=[])
    peak = int(np.argmax(abs(added))) // 2
    delta = (peak - anchor) / RATE
    if abs(delta) > 0.08:
        flags.append("peak_away_from_cue")
    energy = _power(original, RATE // 100)
    index = anchor // (RATE // 100)
    local = energy[max(0, index - 5) : index + 6]
    if local.max() > max(1e-7, 3 * np.median(energy)):
        flags.append("existing_accent_check_for_double_hit")
    checks = []
    if speech:
        band = butter(4, [1500, 6000], fs=RATE, btype="bandpass", output="sos")
        source = sosfilt(band, original, axis=0)
        change = sosfilt(band, added, axis=0)
        for span in speech:
            left, right = round(span.start * RATE) - first, round(span.end * RATE) - first
            p = _power(change[left:right], RATE // 20)
            b = _power(source[left:right], RATE // 20)
            ratio = 10 * np.log10((p + 1e-14) / (b + 1e-14))
            loud = p > 1e-8
            highest = float(ratio[loud].max()) if loud.any() else None
            checks.append(dict(start=span.start, end=span.end, max_relative_band_db=highest))
            if highest is not None and highest >= -12 and "speech_overlap" not in flags:
                flags.append("speech_overlap")
    return dict(flags=flags, peak_offset_ms=1000 * delta, speech_checks=checks)


def audition_sfx(ws, base, start, end, at, variants, speech=None):
    """Render matched listening copies while keeping each unadjusted plan and WAV."""
    _portable(base)
    first, stop = _bounds(start, end, 5)
    anchor = round(at * RATE) - first
    if not 0 <= anchor < stop - first:
        raise ValueError("Place the cue within the comparison window.")
    if not 1 <= len(variants) <= 8:
        raise ValueError("Supply one to eight alternatives.")
    options = [SfxVariant.model_validate(v) for v in variants]
    if len({"original", *(v.name.strip().casefold() for v in options)}) != len(options) + 1:
        raise ValueError("Use unique names and reserve Original for the base.")
    spans = [SpeechRange.model_validate(s) for s in speech or []]
    if any(not first <= round(s.start * RATE) < round(s.end * RATE) <= stop for s in spans):
        raise ValueError("Speech intervals must be inside the comparison window.")
    source = _media(ws, base)
    sounds = {e.path for v in options for t in v.tracks for e in t.events}
    records = {}
    for path in sorted(sounds):
        if path == base:
            raise ValueError("Do not add the base as a layer.")
        records[path] = source_record(ws, path)
        if (
            ws.sound_effect(path).samefile(source)
            or records[path].get("processing", {}).get("source") == base
        ):
            raise ValueError("Do not add the base as a layer.")
    pcm, info = decode_window(source, first, stop)
    if len(pcm) != stop - first or info["truncated"]:
        raise ValueError("Incomplete base window.")
    folder = ws.create_run("audition-" + uuid4().hex)
    context = folder / "context.wav"
    sf.write(context, pcm, RATE, subtype="FLOAT")
    duration = len(pcm) / RATE
    original = dict(
        name="Original",
        role="scene",
        events=[
            dict(path=context.relative_to(ws.root).as_posix(), duration=duration, at=0, fade_in=0, fade_out=0)
        ],
    )
    rows = []
    for name, layers in [("Original", [])] + [(v.name, v.model_dump(mode="json")["tracks"]) for v in options]:
        for track in layers:
            for event in track["events"]:
                event["at"] += anchor / RATE
        plan = AudioTimeline(duration=duration, tracks=[original, *layers], ceiling_db=0)
        report = mix_audio(ws, plan)
        if layers:
            selected = {
                event.path: records[event.path] for track in plan.tracks[1:] for event in track.events
            }
            write_json_atomic(
                (ws.root / report["plan"]).with_name("audition-sources.json"),
                dict(version=report["audio_lock"]["version"], sources=selected),
                overwrite=False,
            )
        rendered, _ = sf.read(ws.root / report["master"], dtype="float32")
        if not rows:
            baseline = rendered
        diagnostics = _risks(baseline, rendered, report, first, anchor, spans) if layers else {}
        rows.append(dict(name=name, **report, **diagnostics))
    measurable = [row for row in rows if row["lufs"] is not None and row["peak_dbtp"] is not None]
    target = min((min(row["lufs"], row["lufs"] - row["peak_dbtp"] - 1) for row in measurable), default=None)
    for i, row in enumerate(rows):
        gain = target - row["lufs"] if row in measurable else 0
        samples, _ = sf.read(ws.root / row["master"])
        preview = folder / f"take-{i}.wav"
        sf.write(preview, samples * 10 ** (gain / 20), RATE, subtype="PCM_24")
        row.update(
            preview=preview.relative_to(ws.root).as_posix(), preview_gain_db=gain, matched=row in measurable
        )
    result = dict(
        base=base,
        start=start,
        end=end,
        at=at,
        local_at=anchor / RATE,
        duration=duration,
        target_lufs=target,
        takes=rows,
        listening="not_verified",
        note="Use listen_audio on each preview from 0 to duration. Peaks and band overlap are review hints.",
    )
    write_json_atomic(folder / "comparison.json", result, overwrite=False)
    return result
