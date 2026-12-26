"""Give measurements instead of sound to clients whose model cannot hear."""

import base64
import io
import json

HEARING = (
    "Sound is a required part of the edit even though you cannot hear it. Never skip it: plan it, build it and measure it "
    "after every mix. "
    "Sound does not reach you through this client. Listening replies carry levels and quiet intervals instead. Check timing and "
    "loudness with review_edit.measure, beats with inspect_music and words with inspect_scene.lines. Numbers never tell voice "
    "quality or whether a mix sounds good. Say in critique and delivery that the sound was measured, not heard, and ask the "
    "user to listen when voice takes or a balance are close."
)
WAITING = "A call over two minutes may move to the background. Do independent work or wait for its notice, never poll."
UNHEARD = "measured, not heard"


def hears(session) -> bool:
    """Tell whether the connected client passes sound to its model. Unknown clients keep the sound."""
    info = getattr(getattr(session, "client_params", None), "clientInfo", None)
    return not str(getattr(info, "name", "")).lower().startswith("claude")


def _measured(part):
    """Describe one WAV with the measurements of `review_edit.measure`, on the file clock when it is known."""
    import soundfile as sf
    from mcp.types import TextContent

    from clipflow.sound.mix.mix_measure import levels, quiet_intervals

    pcm, rate = sf.read(io.BytesIO(base64.b64decode(part.data)), always_2d=True, dtype="float32")
    meta = part.meta or {}
    first = round(float(meta.get("clipflow/start", 0)) * rate)
    report = dict(sound=UNHEARD, clock="file" if "clipflow/start" in meta else "excerpt",
                  seconds=[first / rate, (first + len(pcm)) / rate])
    if len(pcm):
        window = levels(pcm, first)
        report.update({key: window[key] for key in ("peak_dbfs", "rms_dbfs", "peak_s")},
                      quiet_intervals_s=quiet_intervals(pcm, first, -70.0)[:100])
    return TextContent(type="text", text=json.dumps(report))


def measure_sound(result):
    """Replace every sound of a reply with its measurements. Other parts keep their order."""
    parts = result[0] if isinstance(result, tuple) else result
    if not isinstance(parts, list) or not any(getattr(part, "type", None) == "audio" for part in parts):
        return result
    parts = [_measured(part) if getattr(part, "type", None) == "audio" else part for part in parts]
    return (parts, *result[1:]) if isinstance(result, tuple) else parts
