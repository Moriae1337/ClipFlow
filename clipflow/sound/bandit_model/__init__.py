"""BandIt Plus inference code, vendored from ZFTurbo/Music-Source-Separation-Training (MIT, see LICENSE).

Source commit a939b38dcf606c6e444aadacd133ef741e4df507, ``models/bandit/core/model``. Changed here: import
lines (package paths, and ``_shims`` in place of torchaudio and pytorch_lightning), and only the musical band
split with the RNN core is kept, which is what the DnR checkpoint uses.
"""
