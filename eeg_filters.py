"""
Step 6 -- SSVEP preprocessing: 6-40 Hz band-pass, 50 Hz notch, 2.5 s decoding window.

Single source of truth for the three numbers; ssvep_speller.py imports them.

    filter_window(x, fs)     zero-phase filter of one decoding window (used by the decoder)
    StreamFilter(fs, n_ch)   causal filter for a live sample stream, keeps its state
                             between chunks (use it when filtering before buffering)
    last_window(buf, fs)     the most recent 2.5 s of a buffer

All filters are second-order sections (sos), which stay numerically stable for a
6 Hz high edge at a 500 Hz sampling rate, where plain (b, a) coefficients may not.
x is always shaped (samples, channels) or (samples,).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos

BANDPASS_HZ = (6.0, 40.0)        # SSVEP band; keeps 8-15.5 Hz targets and 2nd harmonics
BANDPASS_ORDER = 4
NOTCH_HZ = 50.0                  # mains frequency (China / Europe)
NOTCH_Q = 30.0                   # notch width about 1.7 Hz
DECODE_WINDOW_SEC = 2.5          # EEG window handed to the decoder


def design_bandpass(fs: float, lo: float = BANDPASS_HZ[0], hi: float = BANDPASS_HZ[1],
                    order: int = BANDPASS_ORDER) -> np.ndarray:
    nyq = 0.5 * fs
    hi = min(hi, 0.99 * nyq)
    if not 0 < lo < hi:
        raise ValueError(f"band-pass {lo}-{hi} Hz does not fit a {fs:g} Hz sampling rate")
    return butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def design_notch(fs: float, freq: float = NOTCH_HZ, q: float = NOTCH_Q) -> Optional[np.ndarray]:
    if not freq or not 0 < freq < 0.5 * fs:
        return None
    b, a = iirnotch(freq, q, fs=fs)
    return tf2sos(b, a)


def design_chain(fs: float, notch_hz: Optional[float] = NOTCH_HZ) -> np.ndarray:
    """Notch first, then band-pass, as one sos cascade."""
    parts = []
    notch = design_notch(fs, notch_hz) if notch_hz else None
    if notch is not None:
        parts.append(notch)
    parts.append(design_bandpass(fs))
    return np.vstack(parts)


def filter_window(x: np.ndarray, fs: float, notch_hz: Optional[float] = NOTCH_HZ) -> np.ndarray:
    """Zero-phase 50 Hz notch + 6-40 Hz band-pass on one window (no phase delay)."""
    x = np.asarray(x, dtype=float)
    sos = design_chain(fs, notch_hz)
    padlen = 3 * (2 * len(sos) + 1)
    if x.shape[0] <= padlen:                       # too short for filtfilt padding
        return sosfilt(sos, x - x.mean(axis=0, keepdims=True), axis=0)
    return sosfiltfilt(sos, x - x.mean(axis=0, keepdims=True), axis=0)


class StreamFilter:
    """
    Causal notch + band-pass for a live stream. Feed chunks in arrival order;
    filter state carries over, so chunk boundaries cause no glitches.
    """

    def __init__(self, fs: float, n_channels: int = 1,
                 notch_hz: Optional[float] = NOTCH_HZ) -> None:
        self.fs = float(fs)
        self.n_channels = int(n_channels)
        self.sos = design_chain(self.fs, notch_hz)
        self._zi: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._zi = None

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=float)
        one_d = x.ndim == 1
        if one_d:
            x = x[:, None]
        if x.shape[0] == 0:
            return x[:, 0] if one_d else x
        if self._zi is None:                       # start from the first sample, no step transient
            zi = sosfilt_zi(self.sos)              # (sections, 2)
            self._zi = zi[:, :, None] * x[0][None, None, :]
        y, self._zi = sosfilt(self.sos, x, axis=0, zi=self._zi)
        return y[:, 0] if one_d else y


def last_window(buf: np.ndarray, fs: float, seconds: float = DECODE_WINDOW_SEC) -> np.ndarray:
    """The newest `seconds` of a (samples, channels) buffer; shorter if not enough yet."""
    n = int(round(seconds * fs))
    return np.asarray(buf)[-n:]
