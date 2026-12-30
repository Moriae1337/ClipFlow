"""Change pitch or tempo on a stereo timeline."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Union

import numpy as np

from clipflow.core.contracts.scalar_curve import ScalarCurve
from clipflow.sound.mix.pcm import RATE, run_filter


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
    audio: np.ndarray,
    semitones: Union[float, ScalarCurve],
    tempo: Union[float, ScalarCurve],
    preserve_formants: bool,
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
        if directory is not None:
            Path(directory, "controls.txt").write_text("\n".join(commands), encoding="ascii")
        result = run_filter(audio, graph, directory=directory)
    if result.returncode:
        error = result.stderr.decode(errors="replace").strip()
        if "no such filter" in error.lower() and "rubberband" in error.lower():
            raise ValueError("Pitch and tempo require FFmpeg with the rubberband filter.")
        raise ValueError(f"FFmpeg pitch and tempo processing failed: {error}")
    samples = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)
    if len(samples) != target:
        raise ValueError(f"Expected {target} frames from Rubber Band, received {len(samples)}.")
    return samples.copy()
