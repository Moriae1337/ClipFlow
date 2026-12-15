"""Describe track processors without importing the renderer or reading media."""

import re
from typing import Optional, get_args

from clipflow.contracts.audio_effects import AudioEffect
from clipflow.contracts.scalar_curve import ScalarCurve

_MODELS = {kind: model for model in get_args(AudioEffect)
           for kind in get_args(model.model_fields["kind"].annotation)}

_TASKS = {
    "lowpass": "Muffle highs, soften treble / приглушити верх",
    "highpass": "Remove low rumble or hum / прибрати гул і низькі частоти",
    "low_shelf": "Adjust bass weight / змінити бас",
    "high_shelf": "Adjust brightness / змінити яскравість",
    "parametric_eq": "Cut a narrow resonance or hum / прибрати вузький резонанс і гул",
    "compressor": "Control peaks or duck from a sidechain / вирівняти гучність голосу",
    "expander": "Reduce quiet background noise / послабити фоновий шум",
    "noise_gate": "Suppress noise in pauses / прибрати шум у паузах",
    "deesser": "Soften sibilance, harsh S sounds and hiss / пом’якшити шипіння та шиплячі",
    "delay": "Echo after contact / відлуння після контакту",
    "reverb": "Add room reflections / додати простір і відлуння",
    "reverse_delay": "Reversed echoes before impact / зворотне відлуння перед ударом",
    "reverse_reverb": "Build a swell before a change / підвести до зміни звуку",
    "chorus": "Thicken with delayed copies / ущільнити звук копіями",
    "phaser": "Sweep phase cancellations / рух фазових провалів",
    "flanger": "Sweeping metallic delay / металевий гребінчастий звук",
    "tremolo": "Pulse volume / пульсація гучності",
    "vibrato": "Oscillate pitch / коливання висоти",
    "ring_modulation": "Metallic robotic sidebands / роботизований голос",
    "frequency_shifter": "Shift frequencies by a fixed offset / зсув частот",
    "saturation": "Soft clipping / м’яке насичення",
    "distortion": "Hard clipping / жорстке спотворення",
    "bitcrusher": "Coarse digital texture / цифрова зернистість",
    "tape_stop": "Slow to a stop and resume / уповільнення до зупинки",
    "stutter": "Repeat a fragment / повторити фрагмент",
    "stereo_width": "Narrow to mono or widen stereo / ширина стерео і моно",
    "doppler": "Moving stereo flyby / підкреслити рух у стерео",
}

_SETTINGS = {
    "lowpass": dict(cutoff_hz=1300), "highpass": dict(cutoff_hz=100),
    "parametric_eq": dict(frequency_hz=1500, gain_db=-4),
    "low_shelf": dict(frequency_hz=400, gain_db=4), "high_shelf": dict(frequency_hz=3200, gain_db=-3),
    "delay": dict(delay_ms=180, repeats=1, mix=.35),
    "reverse_delay": dict(at_s=1, source_s=.1, delay_ms=160),
    "reverse_reverb": dict(at_s=1, lead_s=.6), "stereo_width": dict(width=1.4),
    "tape_stop": dict(start_s=.6, duration_s=.3, resume_s=1.1),
    "stutter": dict(start_s=.6, bpm=100, pattern_beats=[.25, .25]),
    "tremolo": dict(speed_hz=3), "frequency_shifter": dict(shift_hz=75),
    "chorus": dict(voices=[dict(delay_ms=22, depth_ms=4, speed_hz=.7, gain=.6)]),
    "doppler": dict(at_s=1),
}

_NOTES = {
    "delay": "Use delay_ms or both bpm and beats. At mix=1 only repeats remain. Check the contact peak.",
    "reverse_delay": "Use delay_ms or both bpm and beats. Fit non-overlapping copies before at_s and source_s after it.",
    "reverse_reverb": "Fit lead_s before at_s and source_s after it.",
    "reverb": "Allow room for pre-delay and decay before the timeline ends.",
    "chorus": "Each depth_ms must be smaller than delay_ms. Even the processed signal contains direct sound.",
    "tremolo": "Use speed_hz or both bpm and beats.",
    "stutter": "Fit all beat slots on the track. If supplied, use one semitone offset per slot.",
    "tape_stop": "Finish the stop by resume_s. Speed keys span the slowdown from 1 to 0.",
    "compressor": "Sidechain uses another track after its effects and gain. Avoid cycles and unintended double ducking.",
    "deesser": "Listen for missing consonants and dull speech.",
    "noise_gate": "Check quiet word endings and breaths.",
    "expander": "Check recovery after pauses.",
    "stereo_width": "Check the mono sum.",
    "frequency_shifter": "A fixed Hz offset changes frequency ratios. For pitch use event pitch_semitones.",
}

_UNITS = {
    "threshold_db": "dBFS", "bpm": "beats/min", "beats": "beats", "pattern_beats": "beats per slot",
    "semitones": "semitones per slot", "hold_samples": "stereo frames at 48 kHz", "bits": "bits",
    "gain": "linear gain", "mix": "fraction", "feedback": "linear ratio", "gate": "fraction of slot",
    "speed": "speed multiplier", "width": "side multiplier", "pan_amount": "fraction",
    "ratio": "ratio", "q": "quality factor", "slope": "shelf slope", "repeats": "count",
}
_SUFFIXES = {"hz": "Hz", "ms": "ms", "s": "s", "db": "dB", "m": "m", "mps": "m/s", "pct": "%"}


def audio_effect_catalog(query: str = "", kind: Optional[str] = None) -> dict:
    """Search short task descriptions or return one contract with a validated example."""
    if kind is None:
        terms = set(re.findall(r"\w+", query.casefold().replace("_", " ")))
        matches = []
        for name in sorted(_MODELS):
            task = _TASKS[name]
            words = (name.replace("_", " ") + " " + task).casefold().split()
            score = sum(any(w.startswith(term) for w in words) for term in terms if len(term) > 1)
            if not terms or score:
                matches.append((-score, name, task))
        return dict(scope="track", effects=[dict(kind=k, task=t) for _, k, t in sorted(matches)])
    if kind not in _MODELS:
        raise ValueError("Unknown audio effect. Call audio_effect_catalog without kind to list names.")
    model = _MODELS[kind]
    schema = model.model_json_schema()
    fields = model.model_fields
    names = set(fields)
    if "voices" in fields:
        names.update(schema["$defs"]["ChorusVoice"]["properties"])
    units = {}
    for name in sorted(names):
        unit = _UNITS.get(name, _SUFFIXES.get(name.rsplit("_", 1)[-1]))
        if unit:
            units[name] = unit
    automation = {name: ("slowdown" if name == "speed" else "full track") + " progress 0..1"
                  for name, field in fields.items() if ScalarCurve in get_args(field.annotation)}
    example = model(id="fx", kind=kind, **_SETTINGS.get(kind, {})).model_dump(mode="json", exclude_unset=True)
    mix = ("Add reflections or copies to the original." if kind in {"reverse_delay", "reverse_reverb"}
           else "Blend original and processed signals. At 1 use the processed signal.")
    return dict(kind=kind, scope="track", task=_TASKS[kind], parameters=schema,
                example=example, example_context="Insert into track.effects on a 2 s timeline with a unique id.",
                units=units, automation=automation, mix="0 bypasses processing. " + mix,
                notes=_NOTES.get(kind, schema.get("description", "")))
