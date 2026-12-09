"""Stand-ins for the torchaudio, spafe and lightning names the vendored BandIt code imports.

Only the complex STFT pair is real; the musical band split used by the DnR checkpoint needs nothing else.
"""
from types import SimpleNamespace
from typing import Callable, Dict, Optional

import torch
from torch import nn

LightningModule = nn.Module


class Spectrogram(nn.Module):
    """Complex STFT with torchaudio's ``normalized=True`` (window-energy) scaling."""

    def __init__(self, n_fft: int, win_length: Optional[int], hop_length: int, pad_mode: str, pad: int,
                 window_fn: Callable[..., torch.Tensor], wkwargs: Optional[Dict], power: Optional[float] = None,
                 normalized: bool = True, center: bool = True, onesided: bool = True) -> None:
        super().__init__()
        win_length = win_length or n_fft
        # Same buffer name as torchaudio, so checkpoint keys load unchanged.
        self.register_buffer("window", window_fn(win_length, **(wkwargs or {})))
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, win_length
        self.pad_mode, self.normalized, self.center, self.onesided = pad_mode, normalized, center, onesided

    def _scale(self) -> torch.Tensor:
        return self.window.pow(2.0).sum().sqrt()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        shape = waveform.shape
        spec = torch.stft(waveform.reshape(-1, shape[-1]), self.n_fft, self.hop_length, self.win_length,
                          self.window, self.center, self.pad_mode, False, self.onesided, return_complex=True)
        if self.normalized:
            spec = spec / self._scale()
        return spec.reshape(shape[:-1] + spec.shape[-2:])


class InverseSpectrogram(Spectrogram):
    """Inverse of :class:`Spectrogram`."""

    def __init__(self, n_fft: int, win_length: Optional[int], hop_length: int, pad_mode: str, pad: int,
                 window_fn: Callable[..., torch.Tensor], wkwargs: Optional[Dict], normalized: bool = True,
                 center: bool = True, onesided: bool = True) -> None:
        super().__init__(n_fft, win_length, hop_length, pad_mode, pad, window_fn, wkwargs, None,
                         normalized, center, onesided)

    def forward(self, spec: torch.Tensor, length: Optional[int] = None) -> torch.Tensor:
        shape = spec.shape
        spec = spec.reshape(-1, shape[-2], shape[-1])
        if self.normalized:
            spec = spec * self._scale()
        wave = torch.istft(spec, self.n_fft, self.hop_length, self.win_length, self.window, self.center,
                           False, self.onesided, length=length)
        return wave.reshape(shape[:-2] + wave.shape[-1:])


def _missing(*_args, **_kwargs):
    raise NotImplementedError("Only the 'musical' band split is available without torchaudio and spafe")


transforms = SimpleNamespace(Spectrogram=Spectrogram, InverseSpectrogram=InverseSpectrogram)
functional = SimpleNamespace(melscale_fbanks=_missing)
bark_fbanks = SimpleNamespace(bark_filter_banks=_missing)
erb2hz = hz2bark = hz2erb = _create_triangular_filterbank = _missing
