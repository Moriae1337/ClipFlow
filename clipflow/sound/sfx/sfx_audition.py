"""Compare alternate effects on one immutable section of an existing mix."""

from uuid import uuid4

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.core.contracts.sound.sfx import SfxMatch, SfxVariant, SpeechRange
from clipflow.core.files import write_json_atomic
from clipflow.sound.mix.accents import RATE
from clipflow.sound.mix.mix_measure import decode_window
from clipflow.sound.sfx.sfx_recipes import check_portable, source_record
from clipflow.sound.sound_review import sample_bounds
from clipflow.sound.sound_timeline import audio_media, mix_audio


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


def _adapt(ws, excerpts, pcm, anchor, speech_at_cue):
    """Fit up to two sounds to the cue and retain the dry take for comparison."""
    from clipflow.sound.mix.accents import decode_excerpt

    bed = pcm[max(0, anchor - RATE // 5):anchor + RATE // 5]
    rms = 10 * np.log10(float(np.mean(bed ** 2)) + 1e-10)
    target = float(np.clip(rms + 5, -26, -10)) - (6 if speech_at_cue else 0)
    options, layers = [], []
    for i, (path, (start, duration)) in enumerate(excerpts.items(), 1):
        samples = decode_excerpt(ws.sound_effect(path), start, duration)
        if np.max(np.abs(samples)) <= 1e-7:
            raise ValueError("Cannot align silence.")
        energy = np.cumsum(np.r_[0, np.sum(samples ** 2, axis=1)], dtype=np.float64)
        width = min(RATE // 100, len(samples))
        peak = int(np.argmax(energy[width:] - energy[:-width])) + width // 2
        left, right = max(0, peak - anchor), min(len(samples), peak + len(pcm) - anchor)
        event = dict(path=path, offset=start + left / RATE, duration=(right - left) / RATE,
                     at=(left - peak) / RATE, fade_in=.002 if start or left else 0,
                     fade_out=.012 if start or duration < 10 or right < len(samples) else 0)
        name = f"Sound {i}"
        track = dict(name=name, role="sfx", events=[event])
        if i == 1:
            options.append(dict(name="Dry", tracks=[track]))
        fitted = dict(track, events=[dict(event, normalize="peak", level_db=target)])
        layers.append(fitted)
        options.append(dict(name=f"Fitted {i}", tracks=[fitted]))
    if len(layers) == 2:
        options.append(dict(name="Layered", tracks=[dict(t, gain_db=-3) for t in layers]))
    return options, dict(target_peak_db=target, speech_at_cue=speech_at_cue, source_limit_seconds=10)


def _window(start, end, at):
    """Return the window and the cue in samples: first, stop and the cue's offset from the first."""
    first, stop = sample_bounds(start, end, 5)
    anchor = round(at * RATE) - first
    if not 0 <= anchor < stop - first:
        raise ValueError("Place the cue within the comparison window.")
    return first, stop, anchor


def _excerpts(ws, paths):
    """Use search windows when supplied and the first ten seconds for plain paths."""
    if not isinstance(paths, list) or not 1 <= len(paths) <= 2:
        raise ValueError("Choose one or two distinct SFX paths.")
    excerpts = {}
    for item in paths:
        if isinstance(item, str):
            excerpts[ws.portable(item)] = (0, 10)
        else:
            match = SfxMatch.model_validate(item)
            first, stop = sample_bounds(match.best_window.start, match.best_window.end, 10)
            excerpts[ws.portable(match.path)] = (first / RATE, (stop - first) / RATE)
    if len(excerpts) != len(paths):
        raise ValueError("Choose one or two distinct SFX paths.")
    return excerpts


def _choices(variants, speech, paths, first, stop):
    """Validate the alternatives and the speech intervals of the window."""
    if paths is not None and variants is not None:
        raise ValueError("Choose paths for adaptive comparison or explicit variants.")
    if paths is None and (not variants or not 1 <= len(variants) <= 8):
        raise ValueError("Supply one to eight alternatives.")
    options = [SfxVariant.model_validate(v) for v in variants or []]
    if len({"original", *(v.name.strip().casefold() for v in options)}) != len(options) + 1:
        raise ValueError("Use unique names and reserve Original for the base.")
    spans = [SpeechRange.model_validate(s) for s in speech or []]
    if any(not first <= round(s.start * RATE) < round(s.end * RATE) <= stop for s in spans):
        raise ValueError("Speech intervals must be inside the comparison window.")
    return options, spans


def _sound_records(ws, base, source, sounds):
    """Identify every sound used, refusing the base itself or a copy made from it."""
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
    return records


def _render_takes(ws, folder, pcm, options, records, first, anchor, spans):
    """Mix the untouched window and every alternative, with the measured risks of each."""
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
    return rows


def _match_loudness(ws, folder, rows):
    """Write a preview of every take at one loudness and return it, or `None` when none can be measured."""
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
    return target


def audition_sfx(ws, base, start, end, at, variants=None, speech=None, paths=None):
    """Render matched listening copies while keeping each unadjusted plan and WAV."""
    base = ws.portable(base)
    check_portable(base)
    first, stop, anchor = _window(start, end, at)
    options, spans = _choices(variants, speech, paths, first, stop)
    excerpts = _excerpts(ws, paths) if paths is not None else {}
    source = audio_media(ws, base)
    sounds = excerpts or {e.path for v in options for t in v.tracks for e in t.events}
    records = _sound_records(ws, base, source, sounds)
    pcm, info = decode_window(source, first, stop)
    if len(pcm) != stop - first or info["truncated"]:
        raise ValueError("Incomplete base window.")
    if excerpts:
        variants, adaptation = _adapt(ws, excerpts, pcm, anchor, any(s.start <= at < s.end for s in spans))
        options = [SfxVariant.model_validate(v) for v in variants]
    folder = ws.create_run("audition-" + uuid4().hex)
    rows = _render_takes(ws, folder, pcm, options, records, first, anchor, spans)
    target = _match_loudness(ws, folder, rows)
    result = dict(
        **({"adaptation": adaptation} if paths is not None else {}),
        base=base,
        start=start,
        end=end,
        at=at,
        local_at=anchor / RATE,
        duration=len(pcm) / RATE,
        target_lufs=target,
        takes=rows,
        listening="not_verified",
        note="Use listen_audio on each preview from 0 to duration. Peaks and band overlap are review hints.",
    )
    write_json_atomic(folder / "comparison.json", result, overwrite=False)
    return result
