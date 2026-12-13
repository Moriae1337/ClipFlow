"""Process a stereo track in playback order before track gain."""

import math
import subprocess
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional, Union

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

from clipflow.contracts.audio_effects import (
    AudioEffect,
    Bitcrusher,
    Chorus,
    Compressor,
    DeEsser,
    Delay,
    Doppler,
    Drive,
    Expander,
    Flanger,
    FrequencyShifter,
    NoiseGate,
    ParametricEQ,
    Phaser,
    Reverb,
    ReverseDelay,
    ReverseReverb,
    RingModulation,
    ShelfEQ,
    StereoWidth,
    Stutter,
    TapeStop,
    Tremolo,
    Vibrato,
)
from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.rendering.sfx import RATE


def _pitch_commands(curve: ScalarCurve, size: int, guard: int) -> list[str]:
    """Sample normalized pitch every 5 ms on the padded filter input clock."""
    commands = []
    # Compare at command precision so interpolation noise cannot animate a flat curve.
    previous = f"{2 ** (curve.keys[0].value / 12):.10f}"
    for i in range(240, size, 240):
        ratio = f"{2 ** (curve.value_at(i / size) / 12):.10f}"
        if ratio != previous:
            commands.append(f"{(guard + i) / RATE:.8f} rubberband pitch {ratio};")
            previous = ratio
    return commands


def _tempo_commands(curve: ScalarCurve, size: int, guard: int) -> tuple[list[str], int]:
    """Integrate reciprocal speed over 5 ms input blocks and return commands and output frames."""
    commands = []
    output_samples = 0.0
    previous = curve.keys[0].value
    # Empirical 40 ms correction for Rubber Band's short-window tempo response.
    delay = 1920
    for i in range(0, size, 240):
        count = min(240, size - i)
        speed = curve.value_at((i + count / 2) / size)
        output_samples += count / speed
        if round(speed, 10) != round(previous, 10):
            commands.append(f"{(guard + i + delay) / RATE:.8f} rubberband tempo {speed:.10f};")
            previous = speed
    if not commands:
        output_samples = size / previous
    return commands, max(1, round(output_samples))


def pitch_tempo(
    audio: np.ndarray, semitones: Union[float, ScalarCurve], tempo: Union[float, ScalarCurve], preserve_formants: bool
) -> np.ndarray:
    """Shift stereo pitch independently of playback speed at 48 kHz."""
    guard = 4096
    commands = []
    if isinstance(semitones, ScalarCurve):
        commands = _pitch_commands(semitones, len(audio), guard)
        semitones = semitones.keys[0].value
    if isinstance(tempo, ScalarCurve):
        changes, target = _tempo_commands(tempo, len(audio), guard)
        tempo = tempo.keys[0].value
        if commands and changes:
            commands.extend(changes)
            commands.sort(key=lambda line: float(line.split(" ", 1)[0]))
        elif changes:
            commands = changes
    else:
        target = max(1, round(len(audio) / tempo))
    if not commands and semitones == 0 and tempo == 1:
        return audio
    formant = "preserved" if preserve_formants else "shifted"
    # Protect the first attack and flush the analysis window even for short inputs.
    start = round(guard / tempo)
    control = "asetnsamples=n=240:p=0,asendcmd=f=controls.txt," if commands else ""
    window = "window=short:" if commands else ""
    graph = (
        f"adelay={guard}S:all=1,apad=pad_len={RATE // 4},"
        f"{control}rubberband={window}tempo={tempo}:pitch={2 ** (semitones / 12)}:"
        f"formant={formant}:channels=together:pitchq=quality:transients=smooth,"
        f"atrim=start_sample={start}:end_sample={start + target}"
    )
    with TemporaryDirectory() if commands else nullcontext() as directory:
        if commands:
            Path(directory, "controls.txt").write_text("\n".join(commands), encoding="ascii")
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
             "-i", "pipe:0", "-af", graph, "-f", "f32le", "pipe:1"],
            input=audio.astype("<f4", copy=False).tobytes(), capture_output=True, timeout=300, cwd=directory,
        )
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        if "no such filter" in error.lower() and "rubberband" in error.lower():
            raise ValueError("Pitch and tempo require FFmpeg with the rubberband filter.")
        raise ValueError(f"FFmpeg pitch and tempo processing failed: {error}")
    samples = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)
    if len(samples) != target:
        raise ValueError(f"Expected {target} frames from Rubber Band, received {len(samples)}.")
    return samples.copy()


def lowpass(audio: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Filter a continuous stereo buffer without resetting at event boundaries."""
    return _fixed_filter(audio, cutoff_hz, highpass=False)


def _fixed_filter(audio: np.ndarray, cutoff_hz: float, highpass: bool) -> np.ndarray:
    sections = signal.butter(2, cutoff_hz, "high" if highpass else "low", fs=RATE, output="sos")
    return signal.sosfilt(sections, audio, axis=0).astype(np.float32)


def _octave_curve(curve: ScalarCurve) -> ScalarCurve:
    """Interpolate frequency in octaves while keeping the saved recipe in Hz."""
    keys = []
    for key in curve.keys:
        updates = {"value": math.log2(key.value)}
        for name in ("incoming", "outgoing"):
            handle = getattr(key, name)
            if handle:
                updates[name] = handle.model_copy(update={"value": math.log2(handle.value)})
        keys.append(key.model_copy(update=updates))
    return curve.model_copy(update={"keys": tuple(keys)})


def _animated_filter(audio: np.ndarray, curve: ScalarCurve, highpass: bool) -> np.ndarray:
    """Update a stereo Butterworth cutoff every millisecond on the full track clock."""
    first = curve.keys[0].value
    if all(point.value == first for key in curve.keys for point in (key, key.incoming, key.outgoing)
           if point is not None):
        return _fixed_filter(audio, first, highpass)
    octaves = _octave_curve(curve)

    # One complex pole represents the conjugate Butterworth pair. Keep the trapezoidal
    # integrator state across cutoff changes rather than reusing frequency-dependent zi.
    pole = complex(-1, 1) / math.sqrt(2)
    state = np.zeros((1, audio.shape[1]), dtype=np.complex128)
    output = np.empty_like(audio)
    step = RATE // 1000
    for start in range(0, len(audio), step):
        hz = 2 ** octaves.value_at(start / len(audio))
        p = pole * math.tan(math.pi * hz / RATE)
        b = -p / (1 - p)
        block = audio[start:start + step]
        y, final = signal.lfilter([b, b], [1, -(1 + p) / (1 - p)], block, axis=0, zi=state / (1 - p))
        state = final * (1 - p)
        if highpass:
            output[start:start + step] = block - y.real + y.imag
        else:
            output[start:start + step] = y.real + y.imag
    return output


def animated_lowpass(audio: np.ndarray, curve: ScalarCurve) -> np.ndarray:
    return _animated_filter(audio, curve, highpass=False)


def _animated_eq(audio: np.ndarray, effect: ParametricEQ) -> np.ndarray:
    """Update one peaking band every millisecond on the full track clock."""
    frequency, gain, width = effect.frequency_hz, effect.gain_db, effect.q
    octaves = _octave_curve(frequency) if isinstance(frequency, ScalarCurve) else None
    step = RATE // 1000
    output = np.empty_like(audio)
    state = np.zeros((2, audio.shape[1]), dtype=np.float64)
    for start in range(0, len(audio), step):
        t = start / len(audio)
        hz = 2 ** octaves.value_at(t) if octaves is not None else frequency
        db = gain.value_at(t) if isinstance(gain, ScalarCurve) else gain
        q = width.value_at(t) if isinstance(width, ScalarCurve) else width
        amplitude = 10 ** (db / 40)
        g = math.tan(math.pi * hz / RATE)
        k = 1 / (q * amplitude)
        a = 1 / (1 + g * (g + k))
        # Carry the two integrator states, converting to and from SciPy's delay
        # coordinates for each band-pass block, including when the gain is zero.
        zi = a * np.stack((state[0] - g * state[1], -state[0] - g * state[1]))
        block = audio[start:start + step]
        band, final = signal.lfilter(
            [g * a, 0, -g * a], [1, 2 * (g * g - 1) * a, (1 + g * (g - k)) * a],
            block, axis=0, zi=zi,
        )
        state[0] = (final[0] - final[1]) / (2 * a)
        state[1] = -(final[0] + final[1]) / (2 * a * g)
        output[start:start + step] = block + k * (amplitude ** 2 - 1) * band
    return output


def parametric_eq(audio: np.ndarray, effect: ParametricEQ) -> np.ndarray:
    """Apply one peaking biquad independently to each channel."""
    controls = (effect.frequency_hz, effect.gain_db, effect.q)
    if any(isinstance(v, ScalarCurve) for v in controls):
        return _animated_eq(audio, effect)
    omega = math.tau * effect.frequency_hz / RATE
    alpha = math.sin(omega) / (2 * effect.q)
    # Split gain between numerator and denominator so opposite gains are reciprocal.
    amplitude = 10 ** (effect.gain_db / 40)
    middle = -2 * math.cos(omega)
    b = [1 + alpha * amplitude, middle, 1 - alpha * amplitude]
    a = [1 + alpha / amplitude, middle, 1 - alpha / amplitude]
    return signal.lfilter(b, a, audio, axis=0).astype(np.float32)


def shelf_eq(audio: np.ndarray, effect: ShelfEQ) -> np.ndarray:
    """Apply a two-pole shelf with a dimensionless slope."""
    name = "lowshelf" if effect.kind == "low_shelf" else "highshelf"
    graph = f"{name}=f={effect.frequency_hz}:t=s:w={effect.slope}:g={effect.gain_db}:p=2"
    return _filter_stereo(audio, graph, effect.kind)


def expand(audio: np.ndarray, effect: Union[Expander, NoiseGate]) -> np.ndarray:
    """Run linked downward expansion continuously across the stereo track."""
    graph = (
        f"agate=mode=downward:threshold={10 ** (effect.threshold_db / 20)}:"
        f"range={10 ** (-effect.range_db / 20)}:ratio={effect.ratio}:"
        f"attack={effect.attack_ms}:release={effect.release_ms}:"
        "knee=1:detection=rms:link=maximum"
    )
    return _filter_stereo(audio, graph, effect.kind)


def _filter_stereo(audio: np.ndarray, graph: str, kind: str) -> np.ndarray:
    """Return writable stereo samples and reject unexpected filter length changes."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
         "-i", "pipe:0", "-af", graph, "-f", "f32le", "pipe:1"],
        input=audio.astype("<f4", copy=False).tobytes(), capture_output=True, timeout=300,
    )
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"FFmpeg {kind} failed: {error}")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size != audio.size:
        raise ValueError(f"FFmpeg {kind} changed the track length.")
    return samples.reshape(audio.shape).copy()


def deess(audio: np.ndarray, effect: DeEsser) -> np.ndarray:
    """Attenuate the high band without shifting the track or changing stereo balance."""
    kernel = signal.firwin(129, effect.frequency_hz, pass_zero=False, fs=RATE)
    # Include the radii of all three centered filters to avoid block-edge artifacts.
    detector, smoothing = 385, 241
    margin = len(kernel) // 2 + detector // 2 + smoothing // 2
    output = np.empty_like(audio)
    for start in range(0, len(audio), RATE):
        end = min(start + RATE, len(audio))
        left = max(0, start - margin)
        block = audio[left:end + margin]
        high = signal.oaconvolve(block, kernel[:, None], mode="same", axes=0)
        power = uniform_filter1d(high**2, detector, axis=0, mode="constant").max(axis=1)
        db = 10 * np.log10(np.maximum(power, 1e-15))
        reduction = np.clip(.75 * (db - effect.threshold_db), 0, effect.reduction_db)
        reduction = uniform_filter1d(reduction, smoothing, mode="constant")
        core = slice(start - left, end - left)
        delta = np.expm1(-reduction[core, None] * np.log(10) / 20)
        output[start:end] = audio[start:end] + high[core] * delta
    return output


def compress(audio: np.ndarray, effect: Compressor, *, control: Optional[np.ndarray] = None) -> np.ndarray:
    """Apply linked peak compression over one continuous 48 kHz stereo track."""
    threshold = 10 ** (effect.threshold_db / 20)
    makeup = 10 ** (effect.makeup_db / 20)
    options = (
        f"threshold={threshold}:ratio={effect.ratio}:attack={effect.attack_ms}"
        f":release={effect.release_ms}:makeup={makeup}:knee=1:link=maximum:detection=peak"
    )
    if control is None:
        source = audio
        layout = ["-ac", "2"]
        graph = ["-af", "acompressor=" + options]
    else:
        if control.shape != audio.shape:
            raise ValueError("Sidechain and target must share a stereo timeline.")
        # Interleave both tracks on one pipe so the control cannot drift or leak into the mix.
        source = np.column_stack((audio, control))
        layout = ["-ac", "4", "-channel_layout", "quad"]
        graph = ["-filter_complex", "[0:a]asplit=2[m][v];[m]pan=stereo|c0=c0|c1=c1[a];"
                 "[v]pan=stereo|c0=c2|c1=c3[b];[a][b]sidechaincompress=" + options]
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(RATE), *layout,
         "-i", "pipe:0", *graph, "-f", "f32le", "pipe:1"],
        input=source.astype("<f4", copy=False).tobytes(), capture_output=True, check=True, timeout=300,
    )
    samples = np.frombuffer(result.stdout, dtype="<f4")
    if samples.size != audio.size:
        raise ValueError("Compressor changed the track length.")
    # Downstream mixing and track gain operate in place.
    return samples.reshape(audio.shape).copy()


def reverb(audio: np.ndarray, effect: Reverb) -> np.ndarray:
    """Return wet stereo reflections trimmed to the original playback clock."""
    delay = round(effect.pre_delay_ms * RATE / 1000)
    output = np.zeros_like(audio)
    length = len(audio) - delay
    if length <= 0:
        return output

    # Fixed noise makes repeat renders comparable. Normalize the diffuse field
    # before adding early reflections so longer decays do not simply get louder.
    size = round(effect.decay_s * RATE)
    t = np.arange(size) / RATE
    impulse = np.random.default_rng(13).standard_normal((size, 2))
    impulse *= ((1 - np.exp(-t / .006)) * 10 ** (-3 * t / effect.decay_s))[:, None]
    impulse /= np.linalg.norm(impulse, axis=0)
    impulse[0] = .5
    for i, ms in enumerate((7, 13, 23, 31)):
        impulse[round(ms * RATE / 1000), i % 2] += .32 * (-.8) ** i
    sections = signal.butter(2, effect.damping_hz, fs=RATE, output="sos")
    impulse = signal.sosfilt(sections, impulse[:length], axis=0)
    output[delay:] = signal.oaconvolve(audio[:length], impulse, axes=0)[:length]
    return output


def reverse_delay(audio: np.ndarray, effect: ReverseDelay) -> np.ndarray:
    """Place progressively quieter reversed copies backward from the anchor."""
    anchor = round(effect.at_s * RATE)
    size = round(effect.source_s * RATE)
    if anchor + size > len(audio):
        raise ValueError("Reverse delay needs its complete source on the track.")
    fragment = audio[anchor:anchor + size][::-1].copy()
    fade = round(.005 * RATE)
    ramp = np.linspace(0, 1, fade)[:, None]
    fragment[:fade] *= ramp
    fragment[-fade:] *= ramp[::-1]
    output = audio.copy()
    limit = anchor
    for k in range(effect.count):
        end = anchor - round(k * effect.interval_s * RATE)
        start = end - size
        # Fractional periods can make adjacent rounded intervals differ by one frame.
        if start < 0 or end > limit:
            raise ValueError("Reverse delay repeats need complete, nonoverlapping sample windows.")
        output[start:end] += effect.mix * effect.feedback**k * fragment
        limit = start
    return output


def reverse_reverb(audio: np.ndarray, effect: ReverseReverb) -> np.ndarray:
    """Add only the leading reflections, leaving the anchor and later audio intact."""
    anchor = round(effect.at_s * RATE)
    lead = round(effect.lead_s * RATE)
    end = round((effect.at_s + effect.source_s) * RATE)
    if not 0 <= anchor - lead < anchor < end <= len(audio):
        raise ValueError("Reverse reverb needs its complete lead and source on the track.")
    fragment = np.zeros((lead + end - anchor, audio.shape[1]), dtype=audio.dtype)
    fragment[lead:] = audio[anchor:end]
    room = Reverb(id=effect.id, kind="reverb", decay_s=effect.lead_s,
                  pre_delay_ms=0, damping_hz=effect.damping_hz)
    wet = reverb(fragment[::-1], room)[::-1][:lead]
    fade = round(.005 * RATE)
    ramp = np.linspace(0, 1, fade)[:, None]
    wet[:fade] *= ramp
    wet[-fade:] *= ramp[::-1]
    output = audio.copy()
    output[anchor - lead:anchor] += effect.mix * wet
    return output


def delay_offsets(effect: Delay) -> list[int]:
    """Round each audible repeat from the origin to avoid cumulative timing drift."""
    seconds = effect.delay_ms / 1000 if effect.delay_ms is not None else 60 * effect.beats / effect.bpm
    count = effect.repeats if effect.feedback else 1
    return [round(i * seconds * RATE) for i in range(1, count + 1)]


def delay(audio: np.ndarray, effect: Delay) -> np.ndarray:
    """Render wet repeats without extending the stereo timeline."""
    wet = np.zeros_like(audio)
    for i, offset in enumerate(delay_offsets(effect)):
        if offset >= len(audio):
            break
        wet[offset:] += effect.feedback ** i * audio[:-offset]
    return wet


def _control_samples(value: Union[float, ScalarCurve], start: int, end: int, size: int, factor: int = 1):
    """Interpolate millisecond control points and preserve exact key and hold boundaries."""
    if not isinstance(value, ScalarCurve):
        return value
    step = RATE // 1000
    times = list(range(start, end, step)) + [end]
    points = {i * factor: value.value_at(i / size) for i in times}
    for left, right in zip(value.keys, value.keys[1:]):
        if start <= right.at * size <= end:
            pos = right.at * size * factor
            if left.hold:
                points[math.nextafter(pos, 0)] = left.value
            points[pos] = right.value
    xp = sorted(points)
    return np.interp(np.arange(start * factor, end * factor), xp, [points[i] for i in xp])[:, None]


def apply_pan(audio: np.ndarray, pan: Union[float, ScalarCurve]) -> None:
    """Balance stereo channels in place over the event's full playback duration."""
    if not isinstance(pan, ScalarCurve):
        audio *= np.sqrt([1 - pan, 1 + pan])
        return
    for i in range(0, len(audio), RATE):
        j = min(i + RATE, len(audio))
        p = _control_samples(pan, i, j, len(audio))
        p = np.clip(p[:, 0], -1, 1)
        audio[i:j, 0] *= np.sqrt(1 - p)
        audio[i:j, 1] *= np.sqrt(1 + p)


def stereo_width(audio: np.ndarray, effect: StereoWidth) -> np.ndarray:
    """Scale the side signal while preserving the stereo pair's mono average."""
    output = audio.copy()
    for i in range(0, len(audio), RATE):
        j = min(i + RATE, len(audio))
        width = _control_samples(effect.width, i, j, len(audio))
        side = (audio[i:j, :1] - audio[i:j, 1:]) * 0.5
        delta = side * (width - 1)
        output[i:j, :1] += delta
        output[i:j, 1:] -= delta
    return output


def _delayed_samples(audio: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Interpolate causal stereo positions with silence before the track start."""
    left = np.floor(position).astype(np.intp)
    fraction = (position - left)[:, None]
    a = audio[left.clip(min=0)] * (left >= 0)[:, None]
    b = audio[(left + 1).clip(0, len(audio) - 1)] * (left >= -1)[:, None]
    return (1 - fraction) * a + fraction * b


def doppler(audio: np.ndarray, effect: Doppler) -> np.ndarray:
    """Retard stereo samples by travel time relative to the closest point of a flyby."""
    c = 343.0
    beta = effect.speed_mps / c
    a = effect.distance_m / c
    pan = effect.pan_amount if effect.direction == "left_to_right" else -effect.pan_amount
    gain = 10 ** (effect.output_db / 20)
    output = np.empty_like(audio)
    for start in range(0, len(audio), RATE):
        end = min(start + RATE, len(audio))
        i = np.arange(start, end)
        q = i / RATE - effect.at_s + a
        # Solve for emission time relative to closest approach using the causal root.
        u = (q - np.sqrt((beta * q) ** 2 + (1 - beta**2) * a**2)) / (1 - beta**2)
        offset = effect.speed_mps * u
        distance = np.hypot(offset, effect.distance_m)
        position = np.clip((u + effect.at_s) * RATE, -1, i)
        wet = _delayed_samples(audio, position)
        balance = pan * offset / distance
        wet *= (effect.distance_m / distance)[:, None]
        wet *= np.sqrt(np.column_stack((1 - balance, 1 + balance)))
        mix = _control_samples(effect.mix, start, end, len(audio))
        output[start:end] = (1 - mix) * audio[start:end] + mix * (wet * gain)
    return output


def ring_modulation(audio: np.ndarray, effect: RingModulation) -> np.ndarray:
    """Apply a phase-continuous stereo carrier and blend on the full track clock."""
    gain = 10 ** (effect.output_db / 20)
    output = np.empty_like(audio)
    for start in range(0, len(audio), RATE):
        end = min(start + RATE, len(audio))
        i = np.arange(start, end)
        carrier = np.cos(2 * np.pi * effect.carrier_hz * i / RATE)[:, None]
        mix = _control_samples(effect.mix, start, end, len(audio))
        output[start:end] = audio[start:end] * ((1 - mix) + mix * gain * carrier)
    return output


def vibrato(audio: np.ndarray, effect: Vibrato) -> np.ndarray:
    """Apply a shared variable delay to both channels on the full track clock."""
    # The delay slope determines the fractional change in playback speed.
    amp = RATE * effect.depth_pct / (100 * 2 * np.pi * effect.speed_hz)
    gain = 10 ** (effect.output_db / 20)
    output = np.empty_like(audio)
    for start in range(0, len(audio), RATE):
        end = min(start + RATE, len(audio))
        i = np.arange(start, end)
        delay = amp * (1 - np.cos(2 * np.pi * effect.speed_hz * i / RATE))
        wet = _delayed_samples(audio, i - delay)
        mix = _control_samples(effect.mix, start, end, len(audio))
        output[start:end] = (1 - mix) * audio[start:end] + mix * (wet * gain)
    return output


def tremolo(audio: np.ndarray, effect: Tremolo) -> np.ndarray:
    """Pulse both channels in phase with a peak anchored to timeline seconds."""
    hz = effect.speed_hz or effect.bpm / (60 * effect.beats)
    gain = 10 ** (effect.output_db / 20)
    output = np.empty_like(audio)
    for i in range(0, len(audio), RATE):
        j = min(i + RATE, len(audio))
        phase = (np.arange(i, j) / RATE - effect.peak_at_s) * hz
        mix = _control_samples(effect.mix, i, j, len(audio))
        pulse = np.sin(np.pi * phase[:, None]) ** 2
        output[i:j] = audio[i:j] * ((1 - mix) + mix * gain * (1 - pulse))
    return output


def chorus(audio: np.ndarray, effect: Chorus) -> np.ndarray:
    """Sweep delayed copies on the full track clock without extending the timeline."""
    output = np.empty_like(audio)
    weight = .7 + sum(voice.gain for voice in effect.voices)
    gain = 10 ** (effect.output_db / 20)
    for start in range(0, len(audio), RATE):
        end = min(start + RATE, len(audio))
        i = np.arange(start, end)
        dry = audio[start:end]
        wet = .7 * dry
        for voice in effect.voices:
            delay = voice.delay_ms + voice.depth_ms * np.sin(2 * np.pi * voice.speed_hz * i / RATE)
            wet += voice.gain * _delayed_samples(audio, i - delay * RATE / 1000)
        wet /= weight
        mix = _control_samples(effect.mix, start, end, len(audio))
        output[start:end] = (1 - mix) * dry + mix * (wet * gain)
    return output


def modulate(audio: np.ndarray, effect: Union[Phaser, Flanger, FrequencyShifter]) -> np.ndarray:
    """Process a continuous stereo signal and blend it on the full track clock."""
    if isinstance(effect, FrequencyShifter):
        if effect.shift_hz == 0:
            if effect.output_db == 0:
                return audio
            return _blend_modulation(audio, audio, effect)
        graph = f"afreqshift=shift={effect.shift_hz}:order=8"
    elif isinstance(effect, Phaser):
        graph = (
            f"aphaser=in_gain=0.7:out_gain=1:delay={effect.delay_ms}:"
            f"decay={effect.feedback}:speed={effect.speed_hz}:type=s"
        )
    else:
        graph = (
            f"flanger=delay={effect.delay_ms}:depth={effect.depth_ms}:"
            f"regen={effect.feedback * 100}:speed={effect.speed_hz}:"
            "width=100:phase=25:interp=quadratic"
        )
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
         "-i", "pipe:0", "-af", graph, "-f", "f32le", "pipe:1"],
        input=audio.astype("<f4", copy=False).tobytes(), capture_output=True, timeout=300,
    )
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"FFmpeg {effect.kind} failed: {error}")
    wet = np.frombuffer(result.stdout, dtype="<f4")
    if wet.size != audio.size:
        raise ValueError(f"FFmpeg {effect.kind} changed the track length.")
    return _blend_modulation(audio, wet.reshape(audio.shape), effect)


def _blend_modulation(
    audio: np.ndarray, wet: np.ndarray, effect: Union[Phaser, Flanger, FrequencyShifter]
) -> np.ndarray:
    """Apply wet trim before the track-relative mix envelope."""
    gain = 10 ** (effect.output_db / 20)
    output = np.empty_like(audio)
    for i in range(0, len(audio), RATE):
        j = min(i + RATE, len(audio))
        mix = _control_samples(effect.mix, i, j, len(audio))
        output[i:j] = (1 - mix) * audio[i:j] + mix * (wet[i:j] * gain)
    return output


def bitcrusher(audio: np.ndarray, effect: Bitcrusher) -> np.ndarray:
    """Hold and quantize stereo pairs with mix automation on the full track clock."""
    output = np.empty_like(audio)
    scale = 2 ** (effect.bits - 1)
    for i in range(0, len(audio), RATE):
        j = min(i + RATE, len(audio))
        # Global indices keep the hold phase continuous across processing blocks.
        idx = np.arange(i, j)
        wet = audio[idx - idx % effect.hold_samples]
        wet = np.clip(np.rint(wet * scale), -scale, scale - 1) / scale
        mix = _control_samples(effect.mix, i, j, len(audio))
        output[i:j] = (1 - mix) * audio[i:j] + mix * wet
    return output


def drive(audio: np.ndarray, effect: Drive) -> np.ndarray:
    """Shape stereo peaks at four times the sample rate, bounding temporary buffer size."""
    output = np.empty_like(audio)
    size = len(audio)
    for start in range(0, size, RATE):
        end = min(start + RATE, size)
        # Pad by one millisecond on both sides for the two polyphase filter kernels.
        lo, hi = max(0, start - RATE // 1000), min(size, end + RATE // 1000)
        high = signal.resample_poly(audio[lo:hi], 4, 1, axis=0)
        high *= 10 ** (_control_samples(effect.drive_db, lo, hi, size, 4) / 20)
        if effect.kind == "saturation":
            np.tanh(high, out=high)
        else:
            np.clip(high, -1, 1, out=high)
        wet = signal.resample_poly(high, 1, 4, axis=0)[start - lo:end - lo]
        wet *= 10 ** (_control_samples(effect.output_db, start, end, size) / 20)
        mix = _control_samples(effect.mix, start, end, size)
        output[start:end] = audio[start:end] * (1 - mix) + wet * mix
    return output


def tape_stop(audio: np.ndarray, effect: TapeStop) -> np.ndarray:
    """Integrate local speed into stereo source positions without shifting later audio."""
    start = round(effect.start_s * RATE)
    stop = round((effect.start_s + effect.duration_s) * RATE)
    resume = round(effect.resume_s * RATE)
    if not 0 <= start < stop <= resume <= len(audio):
        raise ValueError("Tape stop lies outside the track.")
    n = stop - start
    frames = np.arange(n, dtype=np.float64)
    if effect.speed is None:
        positions = frames - frames * frames / (2 * n)
    else:
        speed = _control_samples(effect.speed, 0, n, n)[:, 0]
        positions = np.empty(n)
        positions[0] = 0
        np.cumsum((speed[:-1] + speed[1:]) * .5, out=positions[1:])

    output = audio.copy()
    for channel in range(audio.shape[1]):
        output[start:stop, channel] = np.interp(positions, frames, audio[start:stop, channel])
    fade = min(n // 4, round(.16 * RATE))
    output[stop - fade:stop] *= np.linspace(1, 0, fade)[:, None]
    output[stop:resume] = 0
    if resume < len(audio):
        # Finish the crossfade before the transient, even with no silent gap.
        count = min(fade, round(.005 * RATE))
        ramp = np.linspace(0, 1, count)[:, None]
        span = slice(resume - count, resume)
        output[span] = output[span] * (1 - ramp) + audio[span] * ramp
    return output


def stutter(audio: np.ndarray, effect: Stutter) -> np.ndarray:
    """Restart the same stereo source on each beat boundary and rejoin the original clock."""
    beats = np.cumsum([0, *effect.pattern_beats])
    edges = np.rint((effect.start_s + beats * 60 / effect.bpm) * RATE).astype(int)
    start, end = edges[0], edges[-1]
    if not 0 <= start < end <= len(audio):
        raise ValueError("Stutter lies outside the track.")
    output = audio.copy()
    output[start:end] = 0
    fade = round(.004 * RATE)
    for i, (left, right) in enumerate(zip(edges, edges[1:])):
        count = round((right - left) * effect.gate)
        pitch = effect.semitones[i] if effect.semitones is not None else 0
        if pitch:
            rate = Fraction(2 ** (-pitch / 12)).limit_denominator(96)
            # Read only the required prefix plus filter padding, never the next downbeat.
            needed = math.ceil(count / rate) + 32
            source = audio[start:min(start + needed, end)]
            hit = signal.resample_poly(source, rate.numerator, rate.denominator, axis=0)[:count]
        else:
            hit = audio[start:start + count]
        slot = output[left:left + len(hit)]
        slot[:] = hit
        ramp = np.linspace(0, 1, min(fade, len(hit) // 2))[:, None]
        if i:
            slot[:len(ramp)] *= ramp
        elif pitch:
            slot[:len(ramp)] = slot[:len(ramp)] * ramp + audio[start:start + len(ramp)] * (1 - ramp)
        slot[-len(ramp):] *= 1 - ramp
    if end < len(audio):
        n = min(fade, (end - edges[-2]) // 2)
        ramp = np.linspace(0, 1, n)[:, None]
        output[end - n:end] = output[end - n:end] * (1 - ramp) + audio[end - n:end] * ramp
    return output


def apply_effects(audio: np.ndarray, effects: list[AudioEffect], *,
                  sidechains: Optional[dict[str, Optional[np.ndarray]]] = None) -> np.ndarray:
    """Return the original buffer on bypass and a separate buffer otherwise."""
    for effect in effects:
        if not effect.enabled or effect.mix == 0:
            continue
        if isinstance(effect, Doppler):
            audio = doppler(audio, effect)
            continue
        if isinstance(effect, RingModulation):
            audio = ring_modulation(audio, effect)
            continue
        if isinstance(effect, Vibrato):
            if effect.depth_pct == 0 and effect.output_db == 0:
                continue
            audio = vibrato(audio, effect)
            continue
        if isinstance(effect, Tremolo):
            audio = tremolo(audio, effect)
            continue
        if isinstance(effect, Chorus):
            audio = chorus(audio, effect)
            continue
        if isinstance(effect, (Phaser, Flanger, FrequencyShifter)):
            audio = modulate(audio, effect)
            continue
        if isinstance(effect, Bitcrusher):
            audio = bitcrusher(audio, effect)
            continue
        if isinstance(effect, Drive):
            audio = drive(audio, effect)
            continue
        if isinstance(effect, ReverseDelay):
            audio = reverse_delay(audio, effect)
            continue
        if isinstance(effect, ReverseReverb):
            audio = reverse_reverb(audio, effect)
            continue
        if isinstance(effect, StereoWidth):
            if effect.width == 1:
                continue
            processed = stereo_width(audio, effect)
        elif isinstance(effect, Stutter):
            processed = stutter(audio, effect)
        elif isinstance(effect, TapeStop):
            processed = tape_stop(audio, effect)
        elif isinstance(effect, Delay):
            processed = delay(audio, effect)
        elif isinstance(effect, Reverb):
            processed = reverb(audio, effect)
        elif isinstance(effect, (Expander, NoiseGate)):
            if effect.ratio == 1 or effect.range_db == 0:
                continue
            processed = expand(audio, effect)
        elif isinstance(effect, DeEsser):
            if effect.reduction_db == 0:
                continue
            processed = deess(audio, effect)
        elif isinstance(effect, Compressor):
            if effect.ratio == 1 and effect.makeup_db == 0:
                continue
            control = None
            if effect.sidechain_track is not None:
                if sidechains is None or effect.sidechain_track not in sidechains:
                    raise ValueError(f"Missing sidechain signal: {effect.sidechain_track}")
                control = sidechains[effect.sidechain_track]
                if control is None:
                    continue
            processed = compress(audio, effect, control=control)
        elif isinstance(effect, ShelfEQ):
            if effect.gain_db == 0:
                continue
            processed = shelf_eq(audio, effect)
        elif isinstance(effect, ParametricEQ):
            if effect.gain_db == 0:
                continue
            processed = parametric_eq(audio, effect)
        elif isinstance(effect.cutoff_hz, ScalarCurve):
            processed = _animated_filter(audio, effect.cutoff_hz, effect.kind == "highpass")
        else:
            processed = _fixed_filter(audio, effect.cutoff_hz, effect.kind == "highpass")
        if effect.mix < 1:
            processed -= audio
            processed *= effect.mix
            processed += audio
        audio = processed
    return audio
