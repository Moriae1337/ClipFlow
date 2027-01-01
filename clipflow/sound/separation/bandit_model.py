"""BandIt Plus inference, vendored from ZFTurbo/Music-Source-Separation-Training (MIT, see LICENSE-bandit).

Source commit a939b38dcf606c6e444aadacd133ef741e4df507, ``models/bandit/core/model``.
ClipFlow keeps only DnR inference with musical bands and PyTorch spectral transforms. Attribute names match the checkpoint.
"""

import numpy as np
import torch
from librosa import hz_to_midi, midi_to_hz
from torch import nn


class Spectrogram(nn.Module):
    """Compute a window-normalized complex STFT of the last axis."""

    def __init__(self, n_fft: int, hop_length: int) -> None:
        super().__init__()
        self.register_buffer("window", torch.hann_window(n_fft))
        self.n_fft, self.hop_length = n_fft, hop_length

    def _scale(self) -> torch.Tensor:
        return self.window.pow(2.0).sum().sqrt()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Return `[..., frequency, frame]`."""
        shape = waveform.shape
        spec = torch.stft(
            waveform.reshape(-1, shape[-1]), self.n_fft, self.hop_length,
            window=self.window, pad_mode="constant", return_complex=True,
        )
        return (spec / self._scale()).reshape(shape[:-1] + spec.shape[-2:])


class InverseSpectrogram(Spectrogram):
    """Return a normalized STFT to a waveform of a given length."""

    def forward(self, spec: torch.Tensor, length: int) -> torch.Tensor:
        """Return `length` samples on the last axis."""
        shape = spec.shape
        wave = torch.istft(
            spec.reshape(-1, shape[-2], shape[-1]) * self._scale(),
            self.n_fft, self.hop_length, window=self.window, length=length,
        )
        return wave.reshape(shape[:-2] + wave.shape[-1:])


def musical_bands(n_fft: int, fs: int, n_bands: int) -> tuple[list[tuple[int, int]], list[torch.Tensor]]:
    """Return half-open FFT bin ranges and normalized overlap weights in checkpoint order."""
    n_freqs = n_fft // 2 + 1
    df = fs / (2 * (n_freqs - 1))
    f_max = fs / 2
    bandwidth_mult = np.power(2.0, np.log2(f_max / df) / n_bands)
    midi_points = np.linspace(max(0, hz_to_midi(df)), hz_to_midi(f_max), n_bands)
    hz_pts = midi_to_hz(midi_points)
    low_bins = np.floor((hz_pts / bandwidth_mult) / df).astype(int)
    high_bins = np.ceil((hz_pts * bandwidth_mult) / df).astype(int)

    # The outer bands extend to DC and Nyquist. Keep float64 weights as in the training model.
    low_bins[0] = 0
    high_bins[-1] = n_freqs - 1
    coverage = torch.zeros(n_freqs, dtype=torch.float64, device="cpu")
    ranges = []
    for low, high in zip(low_bins, high_bins):
        start, end = int(low), min(int(high) + 1, n_freqs)
        if start < end:
            coverage[start:end] += 1
            ranges.append((start, end))
    return ranges, [coverage[start:end].reciprocal() for start, end in ranges]


class NormFC(nn.Module):
    """Embed the real and imaginary bins of one band."""

    def __init__(self, bandwidth: int, emb_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(2 * bandwidth)
        self.fc = nn.Linear(2 * bandwidth, emb_dim)

    def forward(self, band: torch.Tensor) -> torch.Tensor:
        """Normalize the bins before the linear layer."""
        return self.fc(self.norm(band))


class BandSplitModule(nn.Module):
    """Split a spectrum into overlapping bands and embed each one."""

    def __init__(self, band_specs: list[tuple[int, int]], emb_dim: int) -> None:
        super().__init__()
        self.band_specs = band_specs
        self.emb_dim = emb_dim
        self.norm_fc_modules = nn.ModuleList(NormFC(end - start, emb_dim) for start, end in band_specs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Keep real bins before imaginary bins, as in the checkpoint."""
        batch, _, _, frames = x.shape
        features = torch.zeros((batch, len(self.band_specs), frames, self.emb_dim), device=x.device)
        bins = torch.view_as_real(x).permute(0, 3, 1, 4, 2)
        for i, layer in enumerate(self.norm_fc_modules):
            start, end = self.band_specs[i]
            features[:, i] = layer(bins[..., start:end].flatten(2).contiguous())
        return features


class ResidualRNN(nn.Module):
    """Add the output of a bidirectional GRU to its input."""

    def __init__(self, emb_dim: int, rnn_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.rnn = nn.GRU(emb_dim, rnn_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(2 * rnn_dim, emb_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Run each sequence independently by folding the other axis into the batch."""
        batch, groups, length, _ = z.shape
        sequences = self.norm(z).flatten(0, 1).contiguous()
        hidden, _ = self.rnn(sequences)
        return self.fc(hidden.reshape(batch, groups, length, -1)) + z


class SeqBandModellingModule(nn.Module):
    """Alternate recurrent layers over time and over bands."""

    def __init__(self, n_modules: int, emb_dim: int, rnn_dim: int) -> None:
        super().__init__()
        self.seqband = nn.ModuleList(ResidualRNN(emb_dim, rnn_dim) for _ in range(2 * n_modules))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Each pair processes time, then bands, restoring the input axis order."""
        for layer in self.seqband:
            z = layer(z).transpose(1, 2)
        return z


class NormMLP(nn.Module):
    """Decode one band's features into a complex mask."""

    def __init__(self, emb_dim: int, mlp_dim: int, bandwidth: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.hidden = torch.jit.script(nn.Sequential(nn.Linear(emb_dim, mlp_dim), nn.Tanh()))
        self.output = torch.jit.script(nn.Sequential(nn.Linear(mlp_dim, bandwidth * 4), nn.GLU(dim=-1)))
        self.bandwidth = bandwidth

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Decode adjacent real and imaginary components into a single-channel mask."""
        batch, frames, _ = features.shape
        values = self.output(self.hidden(self.norm(features)))
        pairs = values.reshape(batch, frames, 1, self.bandwidth, 2).contiguous()
        return torch.view_as_complex(pairs).permute(0, 2, 3, 1)


class OverlappingMaskEstimationModule(nn.Module):
    """Join the weighted band masks of one stem."""

    def __init__(
        self, band_specs: list[tuple[int, int]], freq_weights: list[torch.Tensor],
        n_freq: int, emb_dim: int, mlp_dim: int,
    ) -> None:
        super().__init__()
        self.n_freq = n_freq
        self.band_specs = band_specs
        self.norm_mlp = nn.ModuleList(NormMLP(emb_dim, mlp_dim, end - start) for start, end in band_specs)
        for index, weight in enumerate(freq_weights):
            self.register_buffer(f"freq_weights/{index}", weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Accumulate overlapping bands in checkpoint order."""
        batch, _, frames, _ = features.shape
        masks = [layer(features[:, i]) for i, layer in enumerate(self.norm_mlp)]
        result = masks[0].new_zeros((batch, 1, self.n_freq, frames))
        for i, mask in enumerate(masks):
            start, end = self.band_specs[i]
            weight = self.get_buffer(f"freq_weights/{i}")[:, None]
            result[:, :, start:end] += mask * weight
        return result


class MultiSourceMultiMaskBandSplitCoreRNN(nn.Module):
    """Share the band features between one mask estimator per stem."""

    def __init__(
        self, stems: list[str], band_specs: list[tuple[int, int]], freq_weights: list[torch.Tensor],
        n_freq: int, n_sqm_modules: int, emb_dim: int, rnn_dim: int, mlp_dim: int,
    ) -> None:
        super().__init__()
        self.band_split = BandSplitModule(band_specs, emb_dim)
        self.tf_model = SeqBandModellingModule(n_sqm_modules, emb_dim, rnn_dim)
        self.mask_estim = nn.ModuleDict({
            stem: OverlappingMaskEstimationModule(band_specs, freq_weights, n_freq, emb_dim, mlp_dim)
            for stem in stems
        })

    def forward(self, spectrum: torch.Tensor) -> list[torch.Tensor]:
        """Process channels independently and restore the original shape for each stem."""
        channels = spectrum.reshape(-1, 1, *spectrum.shape[-2:])
        features = self.tf_model(self.band_split(channels))
        return [(channels * mask(features)).reshape_as(spectrum) for mask in self.mask_estim.values()]


class MultiMaskMultiSourceBandSplitRNNSimple(torch.nn.Module):
    """Separate a waveform batch into the configured stems."""

    def __init__(
        self, stems: list[str], fs: int, n_bands: int, n_fft: int, hop_length: int,
        n_sqm_modules: int, emb_dim: int, rnn_dim: int, mlp_dim: int,
    ) -> None:
        super().__init__()
        self.stft = Spectrogram(n_fft, hop_length)
        self.istft = InverseSpectrogram(n_fft, hop_length)
        ranges, weights = musical_bands(n_fft, fs, n_bands)
        self.bsrnn = MultiSourceMultiMaskBandSplitCoreRNN(
            stems, ranges, weights, n_fft // 2 + 1, n_sqm_modules, emb_dim, rnn_dim, mlp_dim,
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Return waveforms in batch, stem, channel, sample order."""
        with torch.no_grad():
            spectrum = self.stft(batch)
        return torch.stack([self.istft(stem, batch.shape[-1]) for stem in self.bsrnn(spectrum)], dim=1)
