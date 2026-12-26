"""Embed sounds and text queries with the exported CLAP model, without PyTorch or Transformers."""

from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from clipflow.core.onnx_runtime import OnnxModel
from clipflow.sound.mix.accents import RATE
from clipflow.sound.sfx.clap_windows import SHORT

FILES = "clap_text.onnx", "clap_audio.onnx"
_TOKENS = 75
_WINDOW, _HOP = 1024, 480  # Samples at 48 kHz.
_BANDS, _LOWEST, _HIGHEST = 64, 50, 14000


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray:
    """Return Slaney's area-normalized mel filters, `[frequency, band]`."""
    step = 200 / 3
    knee, growth = 1000 / step, np.log(6.4) / 27  # Linear below 1 kHz, logarithmic above.

    def mel(hertz):
        return hertz / step if hertz < 1000 else knee + np.log(hertz / 1000) / growth

    marks = np.linspace(mel(_LOWEST), mel(_HIGHEST), _BANDS + 2)
    edges = np.where(marks < knee, marks * step, 1000 * np.exp(growth * (marks - knee)))
    slopes = edges - np.linspace(0, RATE / 2, _WINDOW // 2 + 1)[:, None]
    widths = np.diff(edges)
    filters = np.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:])
    return np.maximum(filters, 0) * 2 / (edges[2:] - edges[:-2])


def features(sound: np.ndarray) -> np.ndarray:
    """Return the log-mel picture `[1, 1, time, band]` of a mono 48 kHz sound of at most 10 seconds.

    A shorter sound is repeated while it fits whole and then padded with silence, as in training.
    """
    if not 0 < len(sound) <= SHORT:
        raise ValueError("CLAP takes between one sample and 10 seconds of audio.")
    sound = np.tile(np.asarray(sound, np.float64), SHORT // len(sound))
    sound = np.pad(np.pad(sound, (0, SHORT - len(sound))), _WINDOW // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(sound, _WINDOW)[::_HOP]
    power = np.abs(np.fft.rfft(frames * np.hanning(_WINDOW + 1)[:-1])) ** 2
    return (10 * np.log10(np.maximum(power @ _mel_filters(), 1e-10))).astype(np.float32)[None, None]


class ClapOnnx:
    """Open each half of the model only when a query or a sound needs it."""

    def __init__(self, folder: Path):
        self.folder = folder
        text, audio = (folder / name for name in FILES)
        # A search is one short query, answered sooner on the processor than after compiling for a card.
        self._text, self._audio = OnnxModel(text, device="cpu"), OnnxModel(audio)

    @cached_property
    def _tokenizer(self):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>", length=_TOKENS)
        tokenizer.enable_truncation(max_length=_TOKENS)
        return tokenizer

    def text(self, query: str) -> np.ndarray:
        found = self._tokenizer.encode(query)
        return self._text.run({"input_ids": np.array([found.ids], np.int64),
                               "attention_mask": np.array([found.attention_mask], np.int64)})[0]

    def audio(self, sounds) -> np.ndarray:
        """Embed one sound or a list of sounds; the graph takes them one by one."""
        sounds = [sounds] if isinstance(sounds, np.ndarray) and sounds.ndim == 1 else sounds
        return np.concatenate([self._audio.run({"input_features": features(sound)})[0] for sound in sounds])
