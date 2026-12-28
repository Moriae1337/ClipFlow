"""Render independent audio buses in stereo at 48 kHz."""

from collections import Counter
from math import ceil
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import signal

from clipflow.core import processes
from clipflow.core.contracts.sound.audio_effects import Chorus, Delay, Reverb
from clipflow.core.contracts.sound.audio_timeline import AudioEvent, AudioTimeline, GainStage
from clipflow.sound.mix.mix_measure import active_mix, compare_peaks, timing_window, window_peak
from clipflow.sound.mix.pcm import RATE, decode_excerpt, energy_anchor
from clipflow.sound.mix.track_effects import apply_effects, apply_pan, delay_offsets, lowpass, pitch_tempo


def _gain(x, stage: GainStage):
    """Apply local gain automation in place."""
    if not stage.envelope:
        x *= 10 ** (stage.gain_db / 20)
        return
    times = [p.at * RATE for p in stage.envelope]
    values = [p.db for p in stage.envelope]
    for i in range(0, len(x), RATE):
        part = x[i : i + RATE]
        gains = np.interp(np.arange(i, i + len(part)), times, values)
        part *= 10 ** ((stage.gain_db + gains[:, None]) / 20)


VOICE_BAND_HZ = (300, 4000)


def _level_dialogue(x):
    """Even out isolated phrases before applying the editor's gain and fades."""
    done = processes.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
         "-af", "dynaudnorm=f=150:g=9", "-f", "f32le", "-"],
        input=x.astype("<f4", copy=False).tobytes(), check=True, capture_output=True, timeout=90,
    )
    return np.frombuffer(done.stdout, dtype="<f4").reshape(-1, 2).copy()


def render_event(event: AudioEvent, read, *, dialogue=False):
    """Process a source excerpt and locate its anchor in output samples."""
    x = read(event.path, event.offset, event.duration).copy()
    if event.blend:
        offset = event.stem_offset if event.stem_offset is not None else event.offset
        stem = read(event.stem, offset, event.duration)
        if abs(len(stem) - len(x)) > 48:
            raise ValueError("Stem duration differs from the source excerpt by over 1 ms.")
        n = min(len(stem), len(x))
        x = x[:n] * (1 - event.blend) + stem[:n] * event.blend
    source_short = len(x) < event.duration * RATE - 48
    if event.reverse:
        x = x[::-1]
    if event.rate != 1:
        from fractions import Fraction

        rate = Fraction(event.rate).limit_denominator(10000)
        x = signal.resample_poly(x, rate.denominator, rate.numerator, axis=0)
    x = pitch_tempo(x, event.pitch_semitones, event.tempo, event.preserve_formants)
    if event.highpass:
        filt = signal.butter(2, event.highpass, "high", fs=RATE, output="sos")
        x = signal.sosfilt(filt, x, axis=0).astype(np.float32)
    if event.lowpass:
        x = lowpass(x, event.lowpass)
    if dialogue:
        x = _level_dialogue(x)
    apply_pan(x, event.pan)
    if event.normalize:
        norm = np.max(np.abs(x)) if event.normalize == "peak" else np.sqrt(np.mean(x * x))
        if norm <= 1e-7:
            raise ValueError("Cannot normalize silence.")
        x *= 10 ** (event.level_db / 20) / norm
    _gain(x, event)
    for seconds, block in [(event.fade_in, x), (event.fade_out, x[::-1])]:
        count = round(seconds * RATE)
        if count:
            n = min(count, len(x))
            block[:n] *= (np.arange(n) / count)[:, None]
    anchor = 0
    if event.anchor != "start":
        if np.max(abs(x)) < 1e-7:
            raise ValueError("Cannot anchor silence.")
        if event.anchor == "peak":
            anchor = int(np.argmax(abs(x))) // 2
        else:
            anchor = energy_anchor(x)
    return x, anchor, source_short


def _duck(envelope, event, left, right):
    """Lower the shared music gain around one event, in place."""
    ramp = round(event.duck_ramp * RATE)
    lo, hi = max(0, left - ramp), min(len(envelope), right + ramp)
    floor = 10 ** (event.duck_db / 20)
    if ramp:
        gain = np.interp(np.arange(lo, hi), [left - ramp, left, right, right + ramp], [1, floor, floor, 1])
    else:
        gain = np.full(hi - lo, floor)
    np.minimum(envelope[lo:hi], gain, out=envelope[lo:hi])


def _duck_dialogue(music, duck, lines):
    """Hold nearby lines in one dip and make extra room in the speech band."""
    spans = []
    for left, right, db, attack in sorted(lines):
        if spans and left - spans[-1][1] < 2 * RATE:
            start, end, depth, ramp = spans[-1]
            spans[-1] = (start, max(right, end), min(db, depth), ramp)
        else:
            spans.append((left, right, db, attack))
    speech = np.ones_like(duck)
    for left, right, db, attack in spans:
        release = 3 * attack
        lo, hi = max(0, left - attack), min(len(duck), right + release)
        t = np.arange(lo, hi)
        depth = np.interp(t, [left - attack, left, right, right + release], [0, 1, 1, 0]) if attack else 1
        gain = 1 - (1 - 10 ** (db / 20)) * (.5 - .5 * np.cos(np.pi * depth))
        np.minimum(speech[lo:hi], gain, out=speech[lo:hi])
    # Zero-phase filtering keeps the speech-band cut aligned with the full-band signal.
    filt = signal.butter(2, VOICE_BAND_HZ, "bandpass", fs=RATE, output="sos")
    # Bound filter scratch space on long songs and skip blocks without dialogue.
    block, padding = 5 * RATE, RATE // 20
    previous = music[:0]
    for start in range(0, len(music), block):
        end = min(start + block, len(music))
        before, previous = previous, music[max(0, end - padding):end].copy()
        if np.all(speech[start:end] == 1):
            continue
        source = np.concatenate((before, music[start:end + padding]))
        band = signal.sosfiltfilt(filt, source, axis=0, padlen=min(15, len(source) - 1))
        music[start:end] += band[len(before):len(before) + end - start] * (speech[start:end, None] - 1)
    np.minimum(duck, speech, out=duck)


def place_event(track, index, read, size):
    """Return the audible samples and their placement on the timeline."""
    event = track.events[index]
    x, anchor, source_short = render_event(event, read, dialogue=track.dialogue_processing)
    start = round(event.at * RATE) - anchor
    left, right = max(0, start), min(size, start + len(x))
    if right <= left or (event.anchor != "start" and not 0 <= start + anchor < size):
        raise ValueError(f"Event outside timeline on {track.name} at index {index}.")
    return x[left - start:right - start], dict(
        track=track.name,
        event=index,
        first_sample=left,
        end_exclusive=right,
        anchor_sample=anchor,
        timeline_anchor=start + anchor,
        trimmed=right - left < len(x),
        source_short=source_short,
    )


def _add_event(bus, duck, lines, track, index, read):
    """Add one event to its bus in place and return its placement."""
    event = track.events[index]
    samples, placement = place_event(track, index, read, len(bus))
    left, right = placement["first_sample"], placement["end_exclusive"]
    bus[left:right] += samples
    if event.duck_db:
        if track.role == "music":
            raise ValueError("Music cannot duck itself.")
        if track.dialogue_processing:
            lines.append((left, right, event.duck_db, round(event.duck_ramp * RATE)))
        else:
            _duck(duck, event, left, right)
    return placement


def mix_timeline(plan: AudioTimeline, read, *, timing=None, diagnostics=None, music_reference=None):
    """Return stereo premaster PCM and placement diagnostics for every audible event."""
    size = round(plan.duration * RATE)
    if size < 1:
        raise ValueError("Audio duration must cover at least one sample.")
    if timing is not None:
        timing = timing_window(plan, timing)
        if diagnostics is None:
            raise ValueError("Timing requires a diagnostics dictionary.")
    music = np.zeros((size, 2), dtype=np.float32)
    result = np.zeros_like(music)
    duck = np.ones(size, dtype=np.float32)
    lines: list[tuple[int, int, float, int]] = []
    reports: list[dict] = []
    order = plan.render_order()
    uses = Counter(name for track in order if not track.muted for name in track.sidechains())
    controls: dict[str, Optional[np.ndarray]] = {}
    for track in order:
        if track.muted:
            if uses[track.name]:
                controls[track.name] = None
            continue
        bus = np.zeros_like(music)
        reports.extend(_add_event(bus, duck, lines, track, i, read) for i in range(len(track.events)))
        selected = timing is not None and track.name == timing.track
        if selected:
            before = window_peak(bus, timing)
        bus = apply_effects(bus, track.effects, sidechains=controls)
        if selected:
            diagnostics["timing"] = compare_peaks(
                before, window_peak(bus, timing), track, reports, timing
            )
        for name in track.sidechains():
            uses[name] -= 1
            if not uses[name]:
                del controls[name]
        _gain(bus, track)
        if uses[track.name]:
            controls[track.name] = bus
        if track.role == "music":
            music += bus
        else:
            result += bus
    if order is not plan.tracks:
        positions = {track.name: i for i, track in enumerate(plan.tracks)}
        reports.sort(key=lambda row: positions[row["track"]])
    if lines:
        _duck_dialogue(music, duck, lines)
    music *= duck[:, None]
    if music_reference is not None:
        music_reference[:] = music
        _gain(music_reference, plan)
    result += music
    _gain(result, plan)
    if not np.isfinite(result).all():
        raise ValueError("Invalid mixed samples.")
    return result, reports


def _excess(pcm):
    """Locate the first 100 over-full-scale intervals before limiting, in stereo sample frames."""
    mask = np.max(abs(pcm), axis=1) > 1
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)
    return dict(
        premaster_over_fs=int(mask.sum()),
        excess_intervals=edges[:100].tolist(),
        excess_truncated=len(edges) > 100,
    )


def _effect_tail(effects):
    """Return how many samples the enabled effects may ring on, with their labels and ids."""
    tail = 0
    kinds = set()
    ids = []
    for effect in effects:
        if not effect.enabled or not effect.mix:
            continue
        if isinstance(effect, Reverb):
            added, kind = round(effect.pre_delay_ms * RATE / 1000) + round(effect.decay_s * RATE) - 1, "Reverb"
        elif isinstance(effect, Delay):
            added, kind = delay_offsets(effect)[-1], "Delay"
        elif isinstance(effect, Chorus) and active_mix(effect.mix):
            ms = max((v.delay_ms + v.depth_ms for v in effect.voices if v.gain > 0), default=0)
            if not ms:
                continue
            added, kind = ceil(ms * RATE / 1000), f"Chorus {effect.id}"
        else:
            continue
        tail += added
        kinds.add(kind)
        ids.append(effect.id)
    return tail, sorted(kinds), ids


def _mix_warnings(plan, events, samples):
    """Point out double ducking and effect tails that the timeline end may cut."""
    tracks = [track for track in plan.tracks if not track.muted]
    audible = {track.name for track in tracks}
    warnings = []
    if any(track.role == "music" and track.sidechains() & audible for track in tracks) and any(
        event.duck_db for track in tracks for event in track.events
    ):
        warnings.append("Music uses both sidechain compression and timed duck_db.")
    # Serial effects extend the preceding tail, even when both fit individually.
    ends = {}
    for event in events:
        name = event["track"]
        ends[name] = max(ends.get(name, 0), event["end_exclusive"])
    for track in tracks:
        tail, kinds, ids = _effect_tail(track.effects)
        if tail and ends[track.name] + tail > samples:
            missing = ends[track.name] + tail - samples
            warnings.append(f"{' + '.join(kinds)} tail on {track.name} may be cut off at the timeline end. "
                            f"Effects {', '.join(ids)} may need up to {ceil(missing * 1000 / RATE)} ms "
                            f"({missing} frames) beyond the end based on event length.")
    return warnings


def limit_master(plan, pcm, destination=None):
    """Write the 24-bit master or return limited stereo samples for level checks."""
    ceiling = 10 ** (plan.ceiling_db / 20)
    result = processes.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-af",
            f"alimiter=limit={ceiling}:level=0:latency=1",
            *(["-c:a", "pcm_s24le", str(destination)] if destination else ["-f", "f32le", "-"]),
        ],
        input=pcm.astype("<f4", copy=False).tobytes(),
        check=True,
        capture_output=True,
        timeout=300,
    )
    if destination is None:
        return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)


def write_master(plan: AudioTimeline, sources: dict[str, Path], destination: Path, *, timing=None):
    """Render one stereo master for preview or delivery."""
    diagnostics: dict = {}
    pcm, events = mix_timeline(plan, lambda path, start, length: decode_excerpt(sources[path], start, length),
                               timing=timing, diagnostics=diagnostics)
    limit_master(plan, pcm, destination)
    return pcm, events, diagnostics


def render_mix(plan: AudioTimeline, sources: dict[str, Path], destination: Path, *, timing=None):
    """Write a sample-limited 24-bit master and measure the resulting waveform."""
    pcm, events, diagnostics = write_master(plan, sources, destination, timing=timing)
    warnings = _mix_warnings(plan, events, len(pcm))
    return dict(
        events=events,
        **diagnostics,
        **({"warnings": warnings} if warnings else {}),
        samples=len(pcm),
        sample_rate=RATE,
        **_excess(pcm),
        **measure_mix(destination),
    )


def measure_mix(path: Path):
    """Measure integrated loudness and oversampled true peak in a full audio decode."""
    import json
    import math

    result = processes.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-nostats",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-af",
            "loudnorm=print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=300,
    )
    # FFmpeg may append its mux summary after the loudness object.
    data, _ = json.JSONDecoder().raw_decode(
        result.stderr[result.stderr.rindex(b"{") :].decode(errors="replace")
    )
    values = dict(
        lufs=float(data["input_i"]), peak_dbtp=float(data["input_tp"]), range_lu=float(data["input_lra"])
    )
    return {key: value if math.isfinite(value) else None for key, value in values.items()}


def replace_sound(video: Path, master: Path, destination: Path):
    """Remux the original encoded picture with a new AAC stereo track."""
    processes.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-i",
            str(video),
            "-i",
            str(master),
            "-map",
            "0:V:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "320k",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        capture_output=True,
        check=True,
        timeout=300,
    )
    return measure_mix(destination)
