#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ssvep_speller.py  --  SSVEP speller for MindShuttle, with predictive spelling.

WHAT THIS IS
------------
A gaze-based spelling interface. Sixteen boxes flicker, each at its own
frequency. The subject LOOKS at one; the visual cortex follows that frequency;
filter-bank canonical correlation analysis (FBCCA) identifies which box was
attended. Training free -- there is no calibration step, because FBCCA needs
none.

Honest description for the thesis: this converts *attention to a visual target*
into text. It does not decode imagined speech. The EEG tells you which box the
subject looked at, not what they wanted to say.

PREDICTIVE SPELLING -- TWO SCREENS
----------------------------------
    LETTER screen   13 characters + MORE + 123 + SPACE
        look at "T"  ->

    WORD screen     14 completions + BACK + DEL
        THE THAT THIS TO THINK ...
        look at "THE" -> types "THE ", returns to the LETTER screen
        look at BACK  -> returns to the LETTER screen keeping the prefix "T"
                         so the next letter refines it to "TH"

Why it matters: one selection costs FLICKER_SEC + FEEDBACK_SEC + REST_SEC
seconds, and rejected trials cost that again. A five-letter word costs six
selections without prediction and often two with it.

THE CRITICAL CONSTRAINT
-----------------------
    Flicker frequency is bound to SCREEN POSITION, never to the label.

Position 0 is 8.0 Hz whatever character it currently shows. If frequency
followed the label, then paging or switching to the word screen would change
which frequency each CCA reference corresponds to, and every decode after the
first page would be wrong. `Slot` enforces this: the frequency is fixed at
construction and the label is the only thing that changes.

HONEST DECODING
---------------
A selection is committed only when the winning target genuinely wins:
  * it beats the runner-up by CONFIDENCE_MARGIN (relative margin), AND
  * it stands out from the rest of the field by Z_MIN standard deviations.
Weak trials are REJECTED, not typed. There is no forced commit anywhere in this
file, and a predicted word enters the text only when `committed` is True.

GROUND TRUTH
------------
In copy-spelling mode the subject is told what to spell, and every trial records
what they were INSTRUCTED to look at alongside what was decoded. Accuracy is
computed from that pair. Free-spelling mode is available for demonstrations but
records no accuracy, and says so rather than reporting a number it cannot
justify.

WHAT CHANGED FROM THE EARLIER VERSION
-------------------------------------
  * frequencies bound to position, not label (see above)
  * two-screen predictive spelling with paging over all 26 letters and 10 digits
  * time-based flicker instead of frame counting, so a dropped frame no longer
    shifts the stimulus frequency
  * no second notch filter: BHB-EEG Station already applied one, and the
    manifest says so
  * the trigger column is stripped by device.py before decoding, so a stimulus
    marker can never be decoded as brain signal
  * stimulus markers are sent to the trigger service, so offline data can be
    re-epoched
  * trials, accuracy and ITR are written to memory.py instead of printed and lost

Install: pip install pygame numpy scipy websockets httpx
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch
from eeg_filters import (BANDPASS_HZ, DECODE_WINDOW_SEC, NOTCH_HZ, filter_window)

# -- project modules; the speller still runs (with reduced function) if absent --
try:
    import device as device_mod
except Exception as _dev_exc:                                  # pragma: no cover
    device_mod = None
    print(f"[ssvep] device.py unavailable ({_dev_exc}); using the legacy "
          f"websocket path")

try:
    import memory as memory_mod
except Exception as _mem_exc:                                  # pragma: no cover
    memory_mod = None
    print(f"[ssvep] memory.py unavailable ({_mem_exc}); results will not be saved")


# ======================================================================
# SECTION 1 -- CONFIGURATION
# ======================================================================

BHB_HTTP = "http://127.0.0.1:8001"
BHB_WS = "ws://127.0.0.1:8001"
EEG_WS_PATH = "/ws/eeg"
EEG_MSG_TYPE = "eeg_data"
MANIFEST_PATH = "mindshuttle.json"

# ---- STIMULUS FREQUENCIES -------------------------------------------
# Sixteen frequencies, 0.5 Hz apart. A 2.5 s window resolves 0.4 Hz, so they still separate.
# Bound to POSITION. Position i always flickers at SLOT_FREQS[i].
SLOT_FREQS: Tuple[float, ...] = (
    8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5,
    12.0, 12.5, 13.0, 13.5, 14.0, 14.5, 15.0, 15.5,
)
N_SLOTS = len(SLOT_FREQS)
GRID_COLS = 4

# ---- TIMING ----------------------------------------------------------
WINDOW_SEC = DECODE_WINDOW_SEC   # EEG window analysed: 2.5 s (see eeg_filters.py)
FLICKER_SEC = WINDOW_SEC         # stimulus duration per trial (>= WINDOW_SEC)
FEEDBACK_SEC = 0.9
REST_SEC = 0.8

# ---- DECODING --------------------------------------------------------
N_HARMONICS = 3
CLASSIFIER = "fbcca"       # "fbcca" (recommended) or "cca"
FB_N_SUBBANDS = 6

# ---- CONFIDENCE GATE -------------------------------------------------
# These keep the results honest. Raising them makes the speller stricter:
# fewer selections, higher accuracy on the ones it does make. Adaptation in
# memory.py may TIGHTEN these; it may never loosen them.
CONFIDENCE_MARGIN = 0.10   # winner must beat runner-up by this relative margin
Z_MIN = 4.0                # ... and stand out by this many standard deviations

# Gross blink/EMG guard. Rejects the trial; never forces an output.
ARTIFACT_K = 8.0

# ---- CHANNELS --------------------------------------------------------
USE_OCCIPITAL_ONLY = True
OCCIPITAL_PRIORITY = ["OZ", "O1", "O2", "POZ",
                      "PO7", "PO3", "PO4", "PO8", "PZ", "P3", "P4", "P7", "P8"]

# ---- PREPROCESSING ---------------------------------------------------
BANDPASS = BANDPASS_HZ              # 6-40 Hz, defined in eeg_filters.py
FILTER_ORDER = 4
#: Fallback only. The real value is read from the manifest, which declares
#: whether the upstream service already removed line noise.
NOTCH_HZ_FALLBACK: Optional[float] = NOTCH_HZ
DEFAULT_FS = 500.0
BUFFER_SEC = 12.0

# ---- LAYOUT ----------------------------------------------------------
LETTER_SLOTS = 12          # characters per page; the bottom row is 4 controls
WORD_SLOTS = 12            # predicted words per screen; same 4 controls below
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
CHARS = LETTERS + DIGITS   # 36 characters = exactly 3 pages of 12
N_CONTROLS = 4
WORD_POOL = 3 * WORD_SLOTS # predictions fetched; NEXT pages through them

# Control labels. Kept distinct from any character so _apply can switch on them.
LBL_NEXT = "NEXT"
LBL_BACK = "BACK"
LBL_DEL = "DELETE"
LBL_SPACE = "SPACE"
LBL_MORE = LBL_NEXT        # old name, kept so older code still imports
CONTROL_LABELS = frozenset({LBL_NEXT, LBL_BACK, LBL_DEL, LBL_SPACE})

# ---- TRIGGER ---------------------------------------------------------
SEND_TRIGGERS = True       # mark stimulus onset/offset in the recording

FS_KEYS = {"sampling_rate", "sample_rate", "samplerate", "sampling_rate_hz",
           "sample_rate_hz", "fs", "srate", "sfreq", "rate"}
CH_NAME_KEYS = {"channel_names", "channels", "ch_names", "selected_channels",
                "names", "montage", "channel_list"}
NCH_KEYS = {"n_channels", "num_channels", "nchannels", "channel_count", "n_ch"}


# ======================================================================
# SECTION 2 -- LAYOUT
# Frequency belongs to the slot. The label is the only thing that moves.
# ======================================================================

@dataclass
class Slot:
    """
    One flickering box.

    `index` and `freq` are fixed for the life of the speller. `label` changes
    every time the screen changes. This separation is the single most important
    invariant in the file: CCA reference signals are built from `freq`, so if
    frequency ever followed the label, decoding would silently break as soon as
    the screen changed.
    """
    index: int
    freq: float
    label: str = ""
    enabled: bool = True

    @property
    def is_control(self) -> bool:
        return self.label in CONTROL_LABELS


class Layout:
    """
    Sixteen slots (4 x 4) whose frequencies never change, plus the screen state that
    decides what each one currently shows. The bottom row is the same on EVERY screen:

        slot 12 NEXT   slot 13 BACK   slot 14 DELETE   slot 15 SPACE

    Screens:
        "letter"  12 characters per page, 3 pages (A-L, M-X, Y-Z + 0-9).
                  NEXT / BACK turn the page.
        "word"    12 predicted words for what has been spelled so far.
                  Choosing a letter switches to this screen at once.
                  NEXT shows the next 12 predictions; BACK returns to the letters.
    """

    def __init__(self, predictor: Any = None,
                 letter_slots: int = LETTER_SLOTS,
                 word_slots: int = WORD_SLOTS) -> None:
        self.slots: List[Slot] = [Slot(i, SLOT_FREQS[i]) for i in range(N_SLOTS)]
        self.predictor = predictor
        self.letter_slots = min(letter_slots, N_SLOTS - N_CONTROLS)
        self.word_slots = min(word_slots, N_SLOTS - N_CONTROLS)

        self.screen = "letter"
        self.page = 0
        self.word_page = 0
        self.prefix = ""                # letters typed toward the current word
        self.typed = ""
        self.candidates: List[str] = []
        self.refresh()

    # -- paging --------------------------------------------------------
    @property
    def n_pages(self) -> int:
        return max(1, math.ceil(len(CHARS) / self.letter_slots))

    def page_chars(self) -> str:
        """Characters on the current page, in fixed alphabetical order (a layout the
        subject can learn; it never re-sorts itself)."""
        start = (self.page % self.n_pages) * self.letter_slots
        return CHARS[start:start + self.letter_slots]

    def visible_words(self) -> List[str]:
        """The predicted words on screen now (one page of the candidate pool)."""
        w = self.word_slots
        return self.candidates[self.word_page * w:(self.word_page + 1) * w]

    @property
    def n_word_pages(self) -> int:
        return max(1, math.ceil(len(self.candidates) / self.word_slots))

    # -- screen construction -------------------------------------------
    def refresh(self) -> None:
        """Rewrite every slot label for the current screen. Frequencies untouched."""
        for s in self.slots:
            s.label = ""
            s.enabled = False

        if self.screen == "letter":
            labels = list(self.page_chars())
            labels += [""] * (self.letter_slots - len(labels))
        else:
            labels = list(self.visible_words())
            labels += [""] * (self.word_slots - len(labels))
        labels += [LBL_NEXT, LBL_BACK, LBL_DEL, LBL_SPACE]

        for i, lab in enumerate(labels[:N_SLOTS]):
            self.slots[i].label = lab
            self.slots[i].enabled = bool(lab)

    # -- active subset -------------------------------------------------
    def active(self) -> List[Slot]:
        """Slots currently showing something. Empty slots stay dark and are
        excluded from decoding so they cannot win a trial."""
        return [s for s in self.slots if s.enabled]

    def active_freqs(self) -> List[float]:
        return [s.freq for s in self.active()]

    def active_labels(self) -> List[str]:
        return [s.label for s in self.active()]

    @property
    def n_active(self) -> int:
        return len(self.active())

    # -- prediction ----------------------------------------------------
    def show_words(self, prefix: str) -> bool:
        """
        Switch to the word screen for `prefix`. Returns False (and stays on the
        letter screen) when there is nothing to show.
        """
        if self.predictor is None or not prefix:
            return False
        cands = self.predictor.complete(prefix, k=WORD_POOL)
        # a word spelled exactly like a control would be read as that control
        cands = [w for w in cands if w.upper() not in CONTROL_LABELS][:WORD_POOL]
        if not cands:
            return False
        self.candidates = cands
        self.word_page = 0
        self.screen = "word"
        self.refresh()
        return True

    def show_letters(self, keep_prefix: bool = True) -> None:
        self.screen = "letter"
        self.candidates = []
        self.word_page = 0
        if not keep_prefix:
            self.prefix = ""
        self.refresh()

    # -- selection -----------------------------------------------------
    def apply(self, label: str) -> Dict[str, Any]:
        """
        Apply one COMMITTED selection.

        Only ever called after the confidence gate passed. Returns a small
        record describing what happened, used for logging and for the trial
        row written to memory.
        """
        out: Dict[str, Any] = {"label": label, "kind": "", "typed_before": self.typed}

        if label == LBL_NEXT:
            out["kind"] = "page"
            if self.screen == "word":
                self.word_page = (self.word_page + 1) % self.n_word_pages
            else:
                self.page = (self.page + 1) % self.n_pages
            self.refresh()

        elif label == LBL_BACK:
            if self.screen == "word":
                out["kind"] = "back"
                self.show_letters(keep_prefix=True)
            else:
                out["kind"] = "page"
                self.page = (self.page - 1) % self.n_pages
                self.refresh()

        elif label == LBL_SPACE:
            self.typed += " "
            self.prefix = ""
            out["kind"] = "space"
            self.show_letters(keep_prefix=False)

        elif label == LBL_DEL:
            # Delete one character and step the prefix back with it, so the
            # word screen stays consistent with what is actually on screen.
            if self.typed:
                self.typed = self.typed[:-1]
            self.prefix = self.prefix[:-1]
            out["kind"] = "delete"
            if self.prefix:
                if not self.show_words(self.prefix):
                    self.show_letters()
            else:
                self.show_letters(keep_prefix=False)

        elif len(label) == 1:
            self.typed += label
            if label.isalpha():
                self.prefix += label
                out["kind"] = "letter"
                if not self.show_words(self.prefix):
                    self.refresh()
            else:
                self.prefix = ""
                out["kind"] = "digit"
                self.refresh()

        elif label:
            # a predicted word: replace the partial prefix with the full word
            if self.prefix and self.typed.upper().endswith(self.prefix.upper()):
                self.typed = self.typed[: len(self.typed) - len(self.prefix)]
            self.typed += label + " "
            self.prefix = ""
            out["kind"] = "word"
            self.show_letters(keep_prefix=False)

        out["typed_after"] = self.typed
        out["screen"] = self.screen
        return out

    def status_line(self) -> str:
        if self.screen == "word":
            return (f"words for '{self.prefix}'  "
                    f"{self.word_page + 1}/{self.n_word_pages}")
        pre = f"  prefix '{self.prefix}'" if self.prefix else ""
        return f"letters  page {self.page + 1}/{self.n_pages}{pre}"


# ======================================================================
# SECTION 3 -- SIGNAL PROCESSING
# ======================================================================

def _design_bandpass(fs: float):
    ny = 0.5 * fs
    lo, hi = BANDPASS
    hi = min(hi, ny * 0.99)
    lo = max(lo, 0.1)
    return butter(FILTER_ORDER, [lo / ny, hi / ny], btype="band")


def _design_notch(fs: float, freq_hz: Optional[float]):
    """Return notch coefficients, or None when the upstream already applied one."""
    if not freq_hz:
        return None
    ny = 0.5 * fs
    if not (0 < freq_hz < ny):
        return None
    return iirnotch(freq_hz / ny, 30.0)


def _design_filter_bank(fs: float, max_sub: int = FB_N_SUBBANDS):
    ny = 0.5 * fs
    hi = min(BANDPASS[1], ny * 0.95)       # sub-bands stay inside the 6-40 Hz band
    banks = []
    for k in range(1, max_sub + 1):
        lo = 8.0 * k
        if lo >= hi - 3.0:
            break
        try:
            banks.append(butter(4, [lo / ny, hi / ny], btype="band"))
        except Exception:
            break
    return banks


def _reference(freq: float, n: int, fs: float,
               n_harm: int = N_HARMONICS) -> np.ndarray:
    """Sine/cosine reference set for one stimulus frequency and its harmonics."""
    t = np.arange(n) / fs
    cols = []
    for h in range(1, n_harm + 1):
        cols.append(np.sin(2 * np.pi * h * freq * t))
        cols.append(np.cos(2 * np.pi * h * freq * t))
    return np.column_stack(cols)


def _cca_max_corr(X: np.ndarray, Y: np.ndarray) -> float:
    """Largest canonical correlation between multichannel X and reference Y."""
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    X = X[:, X.std(axis=0) > 1e-12]
    if X.shape[1] == 0 or Y.shape[1] == 0:
        return 0.0
    try:
        Qx, _ = np.linalg.qr(X)
        Qy, _ = np.linalg.qr(Y)
        s = np.linalg.svd(Qx.T @ Qy, compute_uv=False)
        return float(np.clip(s[0], 0.0, 1.0)) if s.size else 0.0
    except np.linalg.LinAlgError:
        return 0.0


class Decoder:
    """
    FBCCA decoder with an honest confidence gate.

    Filter-bank CCA: the signal is split into sub-bands, CCA is computed against
    each stimulus frequency in each band, and the squared correlations are
    combined with the standard k^-1.25 + 0.25 weighting.

    Reference: Chen, Wang, Gao, Jung & Gao (2015), "Filter bank canonical
    correlation analysis for implementing a high-speed SSVEP-based
    brain-computer interface", J. Neural Eng. 12(4):046008.
    """

    def __init__(self, fs: float, notch_hz: Optional[float]) -> None:
        self.fs = float(fs)
        self.notch_hz = notch_hz
        self.notch = _design_notch(fs, notch_hz)
        self.banks = _design_filter_bank(fs) if CLASSIFIER == "fbcca" else []
        self.weights = [(k ** -1.25 + 0.25) for k in range(1, len(self.banks) + 1)]
        self.bandpass = _design_bandpass(fs)
        self.mode = "fbcca" if self.banks else "cca"
        if CLASSIFIER == "fbcca" and not self.banks:
            print("[ssvep] filter bank could not be built at this rate; "
                  "falling back to plain CCA")
        if self.notch is None:
            print("[ssvep] notch filtering left to the upstream service "
                  "(no second notch applied)")

    # -- scoring -------------------------------------------------------
    def scores(self, window: np.ndarray, freqs: Sequence[float]) -> np.ndarray:
        n = window.shape[0]
        out = np.zeros(len(freqs))
        # 50 Hz notch (when the upstream service has not applied one) + 6-40 Hz band-pass
        x = filter_window(window, self.fs, self.notch_hz)

        if self.mode == "fbcca":
            refs = [_reference(f, n, self.fs) for f in freqs]
            for (b, a), w in zip(self.banks, self.weights):
                try:
                    xf = filtfilt(b, a, x, axis=0)
                except Exception:
                    continue
                for i, Y in enumerate(refs):
                    out[i] += w * (_cca_max_corr(xf, Y) ** 2)
        else:
            b, a = self.bandpass
            xf = filtfilt(b, a, x, axis=0)
            for i, f in enumerate(freqs):
                out[i] = _cca_max_corr(xf, _reference(f, n, self.fs))
        return out

    # -- decision ------------------------------------------------------
    def decide(self, window: Optional[np.ndarray], freqs: Sequence[float],
               ch_idx: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        """
        Decode one trial.

        Returns a dict with `index`, `scores`, `committed`, `z`, `margin` and,
        when nothing was committed, `reason`. `committed` is True only when the
        winner clears BOTH gates. There is no path through this function that
        commits a weak trial.
        """
        blank = {"index": None, "scores": np.zeros(len(freqs)), "committed": False,
                 "z": 0.0, "margin": 0.0, "best": 0.0, "reason": ""}

        need = int(WINDOW_SEC * self.fs * 0.6)
        if window is None or window.shape[0] < need:
            blank["reason"] = "not enough EEG in the window"
            return blank

        X = window[:, list(ch_idx)] if ch_idx else window
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[1] == 0:
            blank["reason"] = "no usable channels"
            return blank

        Xc = X - X.mean(axis=0, keepdims=True)
        sd = float(np.std(Xc))
        if sd <= 0 or float(np.var(X)) < 1e-8:
            blank["reason"] = "flat signal"
            return blank
        if float(np.max(np.abs(Xc))) > ARTIFACT_K * sd:
            blank["reason"] = "artifact (blink or EMG)"
            return blank

        sc = self.scores(X, freqs)
        idx = int(np.argmax(sc))
        order = np.sort(sc)[::-1]
        best = float(order[0])
        second = float(order[1]) if order.size > 1 else 0.0
        margin = (best - second) / best if best > 0 else 0.0
        others = np.delete(sc, idx)
        z = ((best - float(others.mean())) / (float(others.std()) + 1e-9)
             if others.size else 0.0)

        committed = bool(best > 0 and margin >= CONFIDENCE_MARGIN and z >= Z_MIN)
        reason = ""
        if not committed:
            if margin < CONFIDENCE_MARGIN:
                reason = f"margin {margin:.2f} < {CONFIDENCE_MARGIN:.2f}"
            else:
                reason = f"z {z:.1f} < {Z_MIN:.1f}"

        return {"index": idx, "scores": sc, "committed": committed, "z": z,
                "margin": margin, "best": best, "reason": reason}


# ======================================================================
# SECTION 4 -- EEG SOURCE
# Prefers device.py so the trigger column is stripped and the manifest is
# honoured. Falls back to a direct websocket if device.py is unavailable.
# ======================================================================

class _Ring:
    """Fixed-size circular buffer of samples-by-channels."""

    def __init__(self, n_ch: int, capacity: int) -> None:
        self.n_ch = n_ch
        self.cap = max(1, capacity)
        self.buf = np.zeros((self.cap, n_ch), dtype=float)
        self.count = 0
        self.widx = 0
        self.lock = threading.Lock()

    def push(self, block: np.ndarray) -> None:
        m = block.shape[0]
        if m == 0:
            return
        with self.lock:
            if m >= self.cap:
                self.buf[:] = block[-self.cap:]
                self.widx, self.count = 0, self.cap
                return
            end = self.widx + m
            if end <= self.cap:
                self.buf[self.widx:end] = block
            else:
                k = self.cap - self.widx
                self.buf[self.widx:] = block[:k]
                self.buf[:end - self.cap] = block[k:]
            self.widx = end % self.cap
            self.count = min(self.cap, self.count + m)

    def recent(self, n: int) -> np.ndarray:
        with self.lock:
            n = min(n, self.count)
            if n == 0:
                return np.zeros((0, self.n_ch))
            start = (self.widx - n) % self.cap
            if start + n <= self.cap:
                return self.buf[start:start + n].copy()
            k = self.cap - start
            return np.vstack([self.buf[start:], self.buf[:n - k]]).copy()

    @property
    def filled(self) -> int:
        with self.lock:
            return self.count


class EEGSource:
    """
    Continuous EEG for the speller.

    Two paths:
      device -- uses a BCIDevice adapter. Preferred: the adapter has already
                removed the trigger column, scaled to microvolts, and told us
                whether a notch was applied upstream.
      legacy -- raw websocket to /ws/eeg, used only when device.py is missing.
                Kept so the speller still runs on an older checkout, but it
                cannot know about the trigger column, so it warns.
    """

    def __init__(self, dev: Any = None, fs: float = DEFAULT_FS,
                 channel_names: Optional[List[str]] = None,
                 n_trigger_cols: int = 0) -> None:
        self.dev = dev
        self.fs = float(fs)
        self.channel_names = list(channel_names or [])
        self.n_trigger_cols = int(n_trigger_cols)
        self.ring: Optional[_Ring] = None
        self.thread: Optional[threading.Thread] = None
        self.stop_evt = threading.Event()
        self.frames = 0
        self.samples = 0
        self.last_err = ""
        self._warned_width = False

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        target = self._run_device if self.dev is not None else self._run_legacy
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def recent(self, n: int) -> Optional[np.ndarray]:
        return self.ring.recent(n) if self.ring is not None else None

    @property
    def filled(self) -> int:
        return self.ring.filled if self.ring is not None else 0

    def _ensure(self, n_ch: int) -> None:
        if self.ring is None or self.ring.n_ch != n_ch:
            self.ring = _Ring(n_ch, int(self.fs * BUFFER_SEC) + 1)

    # -- device path ---------------------------------------------------
    def _run_device(self) -> None:
        try:
            for frame in self.dev.read_frames(timeout_sec=1.0):
                if self.stop_evt.is_set():
                    break
                if not self.channel_names:
                    self.channel_names = list(frame.ch)
                self._ensure(frame.data.shape[1])
                self.ring.push(frame.data)
                self.frames += 1
                self.samples += frame.n_samples
        except Exception as exc:
            self.last_err = str(exc)
            print(f"[ssvep] EEG stream stopped: {exc}")

    # -- legacy path ---------------------------------------------------
    def _run_legacy(self) -> None:
        import asyncio
        try:
            asyncio.run(self._legacy_loop())
        except Exception as exc:
            self.last_err = str(exc)
            print(f"[ssvep] EEG stream stopped: {exc}")

    async def _legacy_loop(self) -> None:
        import asyncio
        try:
            import websockets
        except ImportError:
            print("[ssvep] websockets is required: pip install websockets")
            return
        url = BHB_WS + EEG_WS_PATH
        while not self.stop_evt.is_set():
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    while not self.stop_evt.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(msg, dict) or msg.get("type") != EEG_MSG_TYPE:
                            continue
                        block = self._normalize(msg.get("data"))
                        if block is None or block.size == 0:
                            continue
                        self._ensure(block.shape[1])
                        self.ring.push(block)
                        self.frames += 1
                        self.samples += block.shape[0]
            except Exception as exc:
                self.last_err = str(exc)
                for _ in range(10):
                    if self.stop_evt.is_set():
                        return
                    await asyncio.sleep(0.1)

    def _normalize(self, data: Any) -> Optional[np.ndarray]:
        """
        Legacy path only: BHB-EEG Station sends samples-by-channels, with a
        trigger column appended when the trigger service is on. Strip it using
        the declared channel count rather than guessing.
        """
        if data is None:
            return None
        a = np.asarray(data, dtype=float)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.ndim != 2:
            return None

        n_eeg = len(self.channel_names)
        if n_eeg and a.shape[1] == n_eeg + self.n_trigger_cols and self.n_trigger_cols:
            return a[:, :n_eeg]
        if n_eeg and a.shape[1] == n_eeg:
            return a
        if n_eeg and not self._warned_width:
            self._warned_width = True
            print(f"[ssvep] frame width {a.shape[1]} matches neither {n_eeg} "
                  f"nor {n_eeg + self.n_trigger_cols}; using all columns. "
                  f"Check the channel configuration.")
        return a


def _deep_find(obj: Any, keys: set, want: str):
    stack = [obj]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k).lower() in keys:
                    if want == "scalar" and isinstance(v, (int, float)) \
                            and not isinstance(v, bool):
                        return v
                    if want == "list" and isinstance(v, list) and v \
                            and all(isinstance(e, str) for e in v):
                        return v
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(node, list):
            stack.extend(node)
    return None


def select_channel_indices(names: Sequence[str]) -> Optional[List[int]]:
    """
    Pick the occipital / parieto-occipital subset, best first.

    Returns None when nothing matches, and the caller then uses every channel
    -- but it prints a warning rather than doing it silently, because a silent
    fallback is how the wrong channels got into CCA before.
    """
    if not names or not USE_OCCIPITAL_ONLY:
        return None
    up = [n.upper() for n in names]
    idx: List[int] = []
    for pref in OCCIPITAL_PRIORITY:
        for i, n in enumerate(up):
            if n == pref and i not in idx:
                idx.append(i)
    if not idx:
        print(f"[ssvep] WARNING: none of the posterior electrodes "
              f"{OCCIPITAL_PRIORITY[:8]} were found in {list(names)}. "
              f"Using all channels; SSVEP quality will be poor.")
        return None
    return idx


# ======================================================================
# SECTION 5 -- SESSION CONTEXT
# Ties together the device, the manifest, memory and the trigger service.
# ======================================================================

@dataclass
class SessionConfig:
    subject_id: str = "S00"
    condition: str = "predictive"     # "plain" or "predictive"
    target_text: str = ""             # copy-spelling ground truth; "" = free
    max_trials: int = 0               # 0 = until the target text is finished
    manifest_path: str = MANIFEST_PATH
    save: bool = True


class SpellerContext:
    """
    Everything the pygame loop needs, assembled once before the window opens.

    Assembly order matters: the manifest decides the sampling rate, the notch,
    the channel names and the impedance limits, so it is read before anything
    else is built.
    """

    def __init__(self, bhb: Any = None, cfg: Optional[SessionConfig] = None) -> None:
        self.cfg = cfg or SessionConfig()
        self.bhb = bhb
        self.manifest = None
        self.device = None
        self.fs = DEFAULT_FS
        self.channel_names: List[str] = []
        self.notch_hz: Optional[float] = NOTCH_HZ_FALLBACK
        self.n_trigger_cols = 0
        self.memory = None
        self.predictor = None
        self.session = None
        self.trigger_ok = False
        self._owns_stream = False

        self._load_manifest()
        self._open_device()
        self._open_memory()

    # -- manifest ------------------------------------------------------
    def _load_manifest(self) -> None:
        if device_mod is None:
            print("[ssvep] no device.py; falling back to /api/config")
            self._config_fallback()
            return
        path = self.cfg.manifest_path
        if not os.path.exists(path):
            print(f"[ssvep] {path} not found. Generate it with:\n"
                  f"        python device.py --emit-manifest {path}")
            self._config_fallback()
            return
        try:
            self.manifest = device_mod.DeviceManifest.load(path, strict=False)
        except Exception as exc:
            print(f"[ssvep] could not read {path}: {exc}")
            self._config_fallback()
            return

        m = self.manifest
        self.fs = float(m.fs)
        self.channel_names = list(m.channel_names)
        self.n_trigger_cols = 1 if m.include_trigger_channel else 0
        # Do NOT notch twice. If the service already did it, we must not.
        self.notch_hz = None if m.notch_applied else (m.notch_hz or NOTCH_HZ_FALLBACK)
        print(f"[ssvep] manifest: {m.summary()}")
        print(f"[ssvep] upstream notch={m.notch_applied}, "
              f"trigger column={m.include_trigger_channel}")

    def _config_fallback(self) -> None:
        """Read what we can from /api/config when there is no manifest."""
        cfg: Dict[str, Any] = {}
        try:
            if self.bhb is not None and hasattr(self.bhb, "get_config"):
                cfg = self.bhb.get_config()
            else:
                import httpx
                cfg = httpx.get(f"{BHB_HTTP}/api/config", timeout=10).json()
        except Exception as exc:
            print(f"[ssvep] /api/config unavailable ({exc}); using defaults")
        fs = _deep_find(cfg, FS_KEYS, "scalar")
        self.fs = float(fs) if fs else DEFAULT_FS
        names = _deep_find(cfg, CH_NAME_KEYS, "list")
        self.channel_names = [str(n) for n in names] if names else []
        trig = (cfg.get("trigger") or {}) if isinstance(cfg, dict) else {}
        self.n_trigger_cols = 1 if trig.get("enabled") else 0
        # /api/config exposes the notch settings; BHB-EEG Station applies it
        # to the websocket stream, so we must not apply it again.
        self.notch_hz = None
        print(f"[ssvep] fallback config: fs={self.fs:g} Hz, "
              f"channels={self.channel_names or 'unknown'}")

    # -- device --------------------------------------------------------
    def _open_device(self) -> None:
        if device_mod is None or self.manifest is None:
            return
        try:
            device_mod.REGISTRY.register_manifest(self.manifest)
            self.device = device_mod.REGISTRY.open(self.manifest.device_id)
        except Exception as exc:
            print(f"[ssvep] could not open the device adapter ({exc}); "
                  f"using the legacy websocket path")
            self.device = None

    def ensure_streaming(self) -> None:
        """Start EEG acquisition if it is not already running."""
        if self.device is not None:
            try:
                st = self.device.get_status()
                if not st.streaming:
                    self.device.start_stream()
                    self._owns_stream = True
                return
            except Exception as exc:
                print(f"[ssvep] could not start the stream via device.py ({exc})")
        try:
            if self.bhb is not None and hasattr(self.bhb, "start_mode"):
                self.bhb.start_mode("eeg")
                self._owns_stream = True
            else:
                import httpx
                with httpx.Client(base_url=BHB_HTTP, timeout=15) as c:
                    c.post("/api/mode/select", json={"mode": "eeg"})
                    c.post("/api/mode/start", json={"mode": "eeg"})
                self._owns_stream = True
        except Exception as exc:
            print(f"[ssvep] could not start EEG mode ({exc}). Connect the "
                  f"device and start EEG first, then re-run.")

    def release_stream(self) -> None:
        if not self._owns_stream:
            return
        try:
            if self.device is not None:
                self.device.stop_stream()
            elif self.bhb is not None and hasattr(self.bhb, "stop_mode"):
                self.bhb.stop_mode("eeg")
        except Exception:
            pass
        self._owns_stream = False

    # -- trigger -------------------------------------------------------
    def start_trigger(self) -> None:
        """
        Open the trigger service so stimulus onsets are written into the
        recording. Without markers the exported file cannot be re-epoched, and
        an offline reviewer cannot verify the timing claims.
        """
        if not SEND_TRIGGERS:
            return
        try:
            if self.device is not None and hasattr(self.device, "start_trigger"):
                self.device.start_trigger()
            elif self.bhb is not None and hasattr(self.bhb, "start_trigger"):
                self.bhb.start_trigger()
            else:
                import httpx
                httpx.post(f"{BHB_HTTP}/api/trigger/start", timeout=10)
            self.trigger_ok = True
            print("[ssvep] trigger service started; stimulus markers will be recorded")
        except Exception as exc:
            self.trigger_ok = False
            print(f"[ssvep] trigger service unavailable ({exc}). The session "
                  f"will run, but the recording will carry no stimulus markers.")

    def stop_trigger(self) -> None:
        if not self.trigger_ok:
            return
        try:
            if self.device is not None and hasattr(self.device, "stop_trigger"):
                self.device.stop_trigger()
            elif self.bhb is not None and hasattr(self.bhb, "stop_trigger"):
                self.bhb.stop_trigger()
            else:
                import httpx
                httpx.post(f"{BHB_HTTP}/api/trigger/stop", timeout=10)
        except Exception:
            pass
        self.trigger_ok = False

    # -- memory --------------------------------------------------------
    def _open_memory(self) -> None:
        if memory_mod is None or not self.cfg.save:
            return
        try:
            self.memory = memory_mod.Memory()
            self.predictor = self.memory.words
            if self.predictor.n_words == 0:
                print("[ssvep] words.txt is empty or missing; prediction is off")
                self.predictor = None
        except Exception as exc:
            print(f"[ssvep] memory unavailable ({exc}); results will not be saved")
            self.memory = None

    def start_session(self, n_targets: int) -> None:
        if self.memory is None:
            return
        montage = ",".join(self.channel_names)
        try:
            self.session = self.memory.store.start_session(
                subject_id=self.cfg.subject_id, paradigm="ssvep",
                device_id=self.manifest.device_id if self.manifest else "",
                montage=montage, fs=self.fs, window_sec=WINDOW_SEC,
                confidence_margin=CONFIDENCE_MARGIN, z_min=Z_MIN,
                n_targets=n_targets, condition=self.cfg.condition,
                workflow_name="ssvep_session")
            print(f"[ssvep] session {self.session.session_id}")
        except Exception as exc:
            print(f"[ssvep] could not open a session record ({exc})")
            self.session = None

    def record_trial(self, index: int, intended: str, selected: Optional[str],
                     committed: bool, confidence: float, z: float,
                     duration: float, reason: str = "") -> None:
        """
        Write one trial. Requires ground truth, so free-spelling records nothing
        -- deliberately, because accuracy without ground truth is not accuracy.
        """
        if self.memory is None or self.session is None or not intended:
            return
        try:
            self.memory.store.record_trial(memory_mod.Trial(
                session_id=self.session.session_id, index=index,
                intended=intended, selected=selected, committed=committed,
                confidence=confidence, z_score=z, duration_sec=duration,
                rejected_reason=reason))
        except Exception as exc:
            print(f"[ssvep] could not record trial {index} ({exc})")

    def finish_session(self, n_targets: int) -> Optional[Dict[str, Any]]:
        if self.memory is None or self.session is None:
            return None
        try:
            return self.memory.store.finalize_session(
                self.session.session_id, n_targets=n_targets)
        except Exception as exc:
            print(f"[ssvep] could not finalise the session ({exc})")
            return None

    def export(self) -> None:
        """Export the raw recording so the EEG matches the trial log."""
        if self.device is None:
            return
        try:
            res = self.device.export(formats=["csv", "edf"])
            print(f"[ssvep] exported: {json.dumps(res, default=str)[:200]}")
        except Exception as exc:
            print(f"[ssvep] export failed ({exc})")

    def close(self) -> None:
        self.stop_trigger()
        self.release_stream()
        if self.memory is not None:
            try:
                self.memory.close()
            except Exception:
                pass


# ======================================================================
# SECTION 6 -- COPY-SPELLING TASK
# Ground truth: what the subject was TOLD to look at, decided before the
# trial runs, never inferred from what the classifier chose.
# ======================================================================

class CopyTask:
    """
    Drives copy-spelling: computes, for the current screen, which slot the
    subject should be looking at in order to produce the target text.

    This is what makes accuracy computable. The cued label is written to the
    trial row before the decode happens, so there is no way for the decoder's
    output to influence the ground truth.

    Free-spelling (`target_text` empty) returns None and the session records no
    accuracy at all.
    """

    def __init__(self, target_text: str) -> None:
        self.target = (target_text or "").upper()
        self.pos = 0                       # index into target of the next char

    @property
    def active(self) -> bool:
        return bool(self.target)

    @property
    def done(self) -> bool:
        return self.active and self.pos >= len(self.target)

    @property
    def remaining(self) -> str:
        return self.target[self.pos:]

    def cue(self, layout: Layout) -> Optional[str]:
        """
        The label the subject should look at now.

        Strategy, in order:
          1. On the word screen, if a candidate completes the remaining target
             word exactly, cue that word -- this is how prediction is exercised.
          2. If it is on another page of predictions cue NEXT, otherwise BACK.
          3. On the letter screen, cue the next character; if it is not on this
             page, cue NEXT.
        """
        if not self.active or self.done:
            return None
        nxt = self.target[self.pos]

        if layout.screen == "word":
            word = self._target_word()
            if word and word in layout.visible_words():
                return word
            if word and word in layout.candidates:
                return LBL_NEXT                # on another page of predictions
            return LBL_BACK

        if nxt == " ":
            return LBL_SPACE
        if nxt in layout.page_chars():
            return nxt
        return LBL_NEXT if layout.n_pages > 1 else None

    def _target_word(self) -> str:
        """The whole word currently being spelled, from its start."""
        start = self.target.rfind(" ", 0, self.pos) + 1
        end = self.target.find(" ", self.pos)
        if end < 0:
            end = len(self.target)
        return self.target[start:end]

    def advance(self, action: Dict[str, Any]) -> None:
        """
        Move the ground-truth pointer after a committed selection.

        Only text-producing actions advance it. Paging, charset switches and
        BACK are navigation: they cost a selection but produce no character,
        which is exactly why selections-per-character is the metric that
        matters rather than raw accuracy.
        """
        kind = action.get("kind")
        if kind in ("letter", "digit"):
            self.pos = min(len(self.target), self.pos + 1)
        elif kind == "space":
            if self.pos < len(self.target) and self.target[self.pos] == " ":
                self.pos += 1
        elif kind == "word":
            word = str(action.get("label", ""))
            start = self.target.rfind(" ", 0, self.pos) + 1
            self.pos = min(len(self.target), start + len(word))
            if self.pos < len(self.target) and self.target[self.pos] == " ":
                self.pos += 1
        elif kind == "delete":
            self.pos = max(0, self.pos - 1)


# ======================================================================
# SECTION 7 -- PYGAME PRESENTATION
# ======================================================================

@dataclass
class TrialLog:
    index: int
    cued: str
    decoded: Optional[str]
    committed: bool
    confidence: float
    z: float
    margin: float
    duration: float
    reason: str = ""
    action: str = ""


class SpellerUI:
    """
    The stimulus window and the trial loop.

    Flicker is TIME based:

        luminance = 0.5 * (1 + sin(2*pi*f*(now - trial_start)))

    The earlier version counted frames and divided by the nominal refresh rate.
    That is accurate only while every frame is delivered on time; one dropped
    frame shifts the phase permanently and biases the stimulus frequency, which
    then no longer matches the CCA reference. Using elapsed wall-clock time
    keeps the presented frequency correct even when the compositor stutters.
    """

    def __init__(self, ctx: SpellerContext, source: EEGSource,
                 layout: Layout, decoder: Decoder,
                 ch_idx: Optional[List[int]],
                 task: CopyTask, stop_evt: threading.Event) -> None:
        self.ctx = ctx
        self.source = source
        self.layout = layout
        self.decoder = decoder
        self.ch_idx = ch_idx
        self.task = task
        self.stop_evt = stop_evt
        self.trials: List[TrialLog] = []
        self.t_start = 0.0

    # -- helpers -------------------------------------------------------
    def _mark(self, tag: str) -> None:
        """Send a stimulus marker. Never allowed to interrupt the loop."""
        if not self.ctx.trigger_ok:
            return
        try:
            dev = self.ctx.device
            if dev is not None and hasattr(dev, "start_trigger"):
                # BHB-EEG Station's trigger service marks on start; a per-trial
                # pulse is issued by re-triggering, which writes an event into
                # the trigger channel of the recording.
                dev.start_trigger()
        except Exception:
            pass

    def run(self) -> None:
        import pygame

        pygame.init()
        pygame.font.init()
        try:
            screen = pygame.display.set_mode((0, 0),
                                             pygame.FULLSCREEN | pygame.SCALED,
                                             vsync=1)
        except Exception:
            print("[ssvep] fullscreen unavailable; using a window")
            screen = pygame.display.set_mode((1280, 800), pygame.RESIZABLE)
        pygame.display.set_caption("SSVEP Speller")
        W, H = screen.get_size()
        clock = pygame.time.Clock()

        try:
            refresh = pygame.display.get_current_refresh_rate() or 60
        except Exception:
            refresh = 60
        if refresh < 20:
            refresh = 60

        # A stimulus above the Nyquist limit of the display cannot be rendered.
        nyq = refresh / 2.0
        too_fast = [f for f in SLOT_FREQS if f >= nyq]
        if too_fast:
            print(f"[ssvep] WARNING: {len(too_fast)} stimulus frequencies are at "
                  f"or above half the {refresh} Hz refresh rate ({too_fast}). "
                  f"They cannot be displayed correctly on this monitor.")

        print(f"[ssvep] display {W}x{H} @ {refresh} Hz | {self.decoder.mode.upper()} "
              f"| fs={self.decoder.fs:g} Hz | gate: margin>={CONFIDENCE_MARGIN:.2f} "
              f"z>={Z_MIN:.1f}")

        # -- geometry --------------------------------------------------
        rows = (N_SLOTS + GRID_COLS - 1) // GRID_COLS
        top_h = int(H * 0.16)
        pad = max(8, int(min(W, H) * 0.018))
        cell_w = (W - pad * (GRID_COLS + 1)) // GRID_COLS
        cell_h = (H - top_h - pad * (rows + 1)) // rows
        rects = []
        for i in range(N_SLOTS):
            r, c = divmod(i, GRID_COLS)
            rects.append(pygame.Rect(pad + c * (cell_w + pad),
                                     top_h + pad + r * (cell_h + pad),
                                     cell_w, cell_h))

        f_big = pygame.font.SysFont("Arial", max(20, int(cell_h * 0.40)), bold=True)
        f_word = pygame.font.SysFont("Arial", max(14, int(cell_h * 0.26)), bold=True)
        f_small = pygame.font.SysFont("Arial", max(13, int(top_h * 0.20)))

        def label_surface(text: str, colour) -> Any:
            """Words get a smaller font so long completions still fit."""
            font = f_big if len(text) <= 3 else f_word
            surf = font.render(text, True, colour)
            if surf.get_width() > cell_w - 12:
                scale = (cell_w - 12) / surf.get_width()
                surf = pygame.transform.smoothscale(
                    surf, (int(surf.get_width() * scale),
                           int(surf.get_height() * scale)))
            return surf

        # -- state -----------------------------------------------------
        state = "REST"
        t_state = time.time()
        self.t_start = time.time()
        trial_i = 0
        last: Optional[Dict[str, Any]] = None
        cued: Optional[str] = None
        running = True
        win_n = int(WINDOW_SEC * self.decoder.fs)

        def draw_top() -> None:
            pygame.draw.rect(screen, (14, 14, 18), pygame.Rect(0, 0, W, top_h))
            shown = self.layout.typed or "(nothing typed yet)"
            screen.blit(f_small.render(shown[-70:], True, (240, 240, 240)),
                        (18, int(top_h * 0.08)))

            if self.task.active:
                tgt = self.task.target
                p = self.task.pos
                line = f"copy:  {tgt[:p]}[{tgt[p:p + 1]}]{tgt[p + 1:]}"
                screen.blit(f_small.render(line[:80], True, (255, 214, 120)),
                            (18, int(top_h * 0.36)))

            if state == "GAZE":
                info = f"look at the flashing box   |   {self.layout.status_line()}"
                if cued:
                    info = f"LOOK AT:  {cued}    |   {self.layout.status_line()}"
            elif state == "FEEDBACK" and last is not None:
                if last["committed"]:
                    info = f"selected: {last['label']}   (z={last['z']:.1f})"
                else:
                    info = (f"unsure - nothing typed  ({last['reason']}; "
                            f"best was {last['label']})")
            else:
                info = "get ready..."
            screen.blit(f_small.render(info[:90], True, (150, 200, 255)),
                        (18, int(top_h * 0.64)))

            n_c = sum(1 for t in self.trials if t.committed)
            n_ok = sum(1 for t in self.trials if t.committed and t.decoded == t.cued)
            stat = (f"trials {len(self.trials)}  committed {n_c}"
                    + (f"  correct {n_ok}" if self.task.active else ""))
            s = f_small.render(stat, True, (140, 140, 150))
            screen.blit(s, (W - s.get_width() - 18, int(top_h * 0.08)))

            health = (f"EEG {self.source.frames} frames"
                      if self.source.frames else "NO EEG DATA")
            hs = f_small.render(health, True,
                                (140, 140, 150) if self.source.frames else (235, 90, 90))
            screen.blit(hs, (W - hs.get_width() - 18, int(top_h * 0.36)))

            es = f_small.render("Esc quit   Backspace delete", True, (110, 110, 120))
            screen.blit(es, (W - es.get_width() - 18, int(top_h * 0.64)))

        # -- main loop -------------------------------------------------
        while running and not self.stop_evt.is_set():
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_BACKSPACE:
                        self.layout.apply(LBL_DEL)

            now = time.time()
            elapsed = now - t_state
            screen.fill((0, 0, 0))
            slots = self.layout.active()

            # ---- GAZE: flicker ---------------------------------------
            if state == "GAZE":
                for slot in self.layout.slots:
                    rect = rects[slot.index]
                    if not slot.enabled:
                        pygame.draw.rect(screen, (10, 10, 12), rect, border_radius=14)
                        continue
                    # TIME-based, not frame-counted.
                    lum = 0.5 * (1.0 + math.sin(2 * math.pi * slot.freq * elapsed))
                    shade = int(round(lum * 255))
                    pygame.draw.rect(screen, (shade, shade, shade), rect,
                                     border_radius=14)
                    colour = (0, 0, 0) if shade > 127 else (255, 255, 255)
                    surf = label_surface(slot.label, colour)
                    screen.blit(surf, surf.get_rect(center=rect.center))

                if elapsed >= FLICKER_SEC:
                    last = self._decode_trial(slots, win_n, cued, trial_i, elapsed)
                    trial_i += 1
                    state, t_state = "FEEDBACK", now

            # ---- FEEDBACK -------------------------------------------
            elif state == "FEEDBACK":
                for slot in self.layout.slots:
                    rect = rects[slot.index]
                    colour = (26, 26, 30)
                    if slot.enabled and last is not None and \
                            slot.index == last.get("slot_index"):
                        colour = (0, 140, 60) if last["committed"] else (150, 120, 0)
                    pygame.draw.rect(screen, colour, rect, border_radius=14)
                    if slot.enabled:
                        surf = label_surface(slot.label, (245, 245, 245))
                        screen.blit(surf, surf.get_rect(center=rect.center))
                if elapsed >= FEEDBACK_SEC:
                    state, t_state = "REST", now

            # ---- REST -----------------------------------------------
            else:
                for slot in self.layout.slots:
                    rect = rects[slot.index]
                    pygame.draw.rect(screen, (24, 24, 28) if slot.enabled
                                     else (10, 10, 12), rect, border_radius=14)
                    if slot.enabled:
                        surf = label_surface(slot.label, (235, 235, 235))
                        screen.blit(surf, surf.get_rect(center=rect.center))
                if elapsed >= REST_SEC:
                    if self.task.active and self.task.done:
                        running = False
                    elif self.ctx.cfg.max_trials and trial_i >= self.ctx.cfg.max_trials:
                        running = False
                    else:
                        cued = self.task.cue(self.layout)
                        if self.task.active and cued is None:
                            print("[ssvep] the target text cannot be reached from "
                                  "this screen; stopping")
                            running = False
                        else:
                            self._mark("trial_start")
                            state, t_state = "GAZE", time.time()

            draw_top()
            pygame.display.flip()
            clock.tick(refresh)

        pygame.quit()
        self.stop_evt.set()

    # -- one trial -----------------------------------------------------
    def _decode_trial(self, slots: List[Slot], win_n: int,
                      cued: Optional[str], index: int,
                      duration: float) -> Dict[str, Any]:
        """
        Decode, gate, and only then act. Ground truth is already fixed.
        """
        freqs = [s.freq for s in slots]
        window = self.source.recent(win_n)
        res = self.decoder.decide(window, freqs, self.ch_idx)

        slot_index: Optional[int] = None
        label = ""
        if res["index"] is not None and res["index"] < len(slots):
            chosen = slots[res["index"]]
            slot_index = chosen.index
            label = chosen.label

        committed = bool(res["committed"] and label)
        action: Dict[str, Any] = {}
        if committed:
            action = self.layout.apply(label)
            if self.task.active:
                self.task.advance(action)

        confidence = float(res["scores"][res["index"]]) if res["index"] is not None else 0.0
        self.trials.append(TrialLog(
            index=index, cued=cued or "", decoded=label if committed else None,
            committed=committed, confidence=confidence, z=float(res["z"]),
            margin=float(res["margin"]), duration=duration,
            reason=res.get("reason", ""), action=str(action.get("kind", ""))))

        self.ctx.record_trial(
            index=index, intended=cued or "", selected=label if committed else None,
            committed=committed, confidence=confidence, z=float(res["z"]),
            duration=duration, reason=res.get("reason", ""))

        # console line: everything a reviewer would want to check
        ranked = ", ".join(f"{s.label or '-'}:{v:.3f}"
                           for s, v in zip(slots, res["scores"]))
        verdict = "COMMITTED" if committed else f"rejected ({res.get('reason', '')})"
        cue_txt = f"cue={cued} " if cued else ""
        mark = ""
        if cued and committed:
            mark = "  OK" if label == cued else "  WRONG"
        print(f"[ssvep] {cue_txt}-> {label or '(none)'} "
              f"z={res['z']:.1f} margin={res['margin']:.2f} {verdict}{mark}")
        print(f"[ssvep]   {ranked}")

        return {"label": label, "committed": committed, "z": res["z"],
                "reason": res.get("reason", ""), "slot_index": slot_index}


# ======================================================================
# SECTION 8 -- CONTROLLER  (the API bci_agent.py calls)
# ======================================================================

class _Controller:
    def __init__(self) -> None:
        self.stop_evt = threading.Event()
        self.threads: List[Optional[threading.Thread]] = []
        self.alive = False
        self.last_result: Optional[Dict[str, Any]] = None


_CTRL: Optional[_Controller] = None
_CTRL_LOCK = threading.Lock()


def _session_report(trials: List[TrialLog], n_targets: int,
                    metrics: Optional[Dict[str, Any]],
                    typed: str, task: CopyTask) -> str:
    """
    Print an honest end-of-session summary.

    Both accuracies are shown. A confidence gate always flatters the accuracy
    over committed trials, so quoting only that number would overstate the
    system; quoting only the other would understate the decoder. Both belong in
    the paper, together with the rejection rate and the chance level.
    """
    lines = ["", "=" * 62, "SESSION SUMMARY", "=" * 62]
    n = len(trials)
    n_com = sum(1 for t in trials if t.committed)
    lines.append(f"trials attempted : {n}")
    lines.append(f"committed        : {n_com}"
                 + (f"   rejected: {n - n_com} ({(n - n_com) / n:.0%})" if n else ""))
    lines.append(f"typed            : {typed!r}")

    if not task.active:
        lines.append("")
        lines.append("Free-spelling session: no ground truth was recorded, so no "
                     "accuracy is reported.")
        lines.append("Use copy-spelling (a target text) for any session that will "
                     "appear in results.")
        lines.append("=" * 62)
        return "\n".join(lines)

    cued = [t for t in trials if t.cued]
    n_ok = sum(1 for t in cued if t.committed and t.decoded == t.cued)
    n_cued_com = sum(1 for t in cued if t.committed)
    lines.append(f"target text      : {task.target!r}")
    lines.append(f"reached          : {task.pos}/{len(task.target)} characters")

    if n_cued_com:
        acc_com = n_ok / n_cued_com
        acc_all = n_ok / len(cued) if cued else 0.0
        lines.append("")
        lines.append(f"accuracy (committed trials) : {acc_com:.1%}  "
                     f"[{n_ok}/{n_cued_com}]")
        lines.append(f"accuracy (all attempts)     : {acc_all:.1%}  "
                     f"[{n_ok}/{len(cued)}]")
        if n_targets >= 2:
            lines.append(f"chance level                : {1 / n_targets:.1%} "
                         f"({n_targets} active targets)")
        if metrics:
            if metrics.get("itr_bits_per_min") is not None:
                lines.append(f"ITR                         : "
                             f"{metrics['itr_bits_per_min']:.1f} bits/min")
            if metrics.get("accuracy_ci95"):
                lo, hi = metrics["accuracy_ci95"]
                lines.append(f"95% CI (Wilson)             : {lo:.1%} - {hi:.1%}")

        n_chars = max(1, task.pos)
        lines.append("")
        lines.append(f"selections per character    : {n / n_chars:.2f}  "
                     f"({n} selections for {task.pos} characters)")
        lines.append("  below 1.00 means prediction saved selections")
    else:
        lines.append("")
        lines.append("No trial was committed, so no accuracy can be reported.")

    lines.append("=" * 62)
    return "\n".join(lines)


def run_speller(bhb: Any = None, block: bool = False, mode: str = "16",
                subject_id: str = "S00", target_text: str = "",
                condition: str = "predictive", max_trials: int = 0,
                manifest: str = MANIFEST_PATH, save: bool = True
                ) -> Dict[str, Any]:
    """
    Open the SSVEP speller.

    Args:
        bhb:         the agent's BHBClient, if it has one. Optional.
        block:       run in this thread instead of a background thread.
        mode:        kept for backward compatibility with the agent's tool call.
                     "plain" disables word prediction; anything else enables it.
        subject_id:  used for the session record and per-subject parameters.
        target_text: what the subject is instructed to spell. REQUIRED for any
                     session whose numbers will be reported. Empty means free
                     spelling, and no accuracy is computed.
        condition:   "predictive" or "plain", recorded with the session so the
                     two arms of the experiment can be compared.
        max_trials:  stop after this many selections. 0 = until the text is done.
    """
    global _CTRL
    with _CTRL_LOCK:
        if _CTRL is not None and _CTRL.alive and \
                any(t and t.is_alive() for t in _CTRL.threads):
            return {"status": "already_running",
                    "message": "The SSVEP speller is already open."}
        try:
            import pygame  # noqa: F401
        except ImportError:
            return {"status": "error",
                    "message": "pygame is not installed. Run: pip install pygame"}
        ctrl = _Controller()
        _CTRL = ctrl

    if str(mode).lower() in ("plain", "nopredict", "no_prediction"):
        condition = "plain"

    cfg = SessionConfig(subject_id=subject_id, condition=condition,
                        target_text=target_text, max_trials=max_trials,
                        manifest_path=manifest, save=save)
    ctx = SpellerContext(bhb=bhb, cfg=cfg)

    # per-subject learned parameters, always within the published bounds
    if ctx.memory is not None:
        try:
            params = ctx.memory.parameters_for(subject_id, "ssvep", {
                "WINDOW_SEC": WINDOW_SEC, "FLICKER_SEC": FLICKER_SEC,
                "CONFIDENCE_MARGIN": CONFIDENCE_MARGIN, "Z_MIN": Z_MIN})
            globals()["WINDOW_SEC"] = float(params["WINDOW_SEC"])
            globals()["FLICKER_SEC"] = max(float(params["FLICKER_SEC"]),
                                           float(params["WINDOW_SEC"]))
            globals()["CONFIDENCE_MARGIN"] = float(params["CONFIDENCE_MARGIN"])
            globals()["Z_MIN"] = float(params["Z_MIN"])
            print(f"[ssvep] parameters for {subject_id}: "
                  f"window={WINDOW_SEC:g}s flicker={FLICKER_SEC:g}s "
                  f"margin={CONFIDENCE_MARGIN:.2f} z_min={Z_MIN:.1f}")
        except Exception as exc:
            print(f"[ssvep] using default parameters ({exc})")

    predictor = ctx.predictor if condition != "plain" else None
    if condition == "plain":
        print("[ssvep] word prediction disabled (condition='plain')")
    layout = Layout(predictor=predictor)

    ctx.ensure_streaming()
    ctx.start_trigger()

    ch_idx = select_channel_indices(ctx.channel_names)
    using = ([ctx.channel_names[i] for i in ch_idx] if ch_idx
             else ctx.channel_names or "all")
    print(f"[ssvep] fs={ctx.fs:g} Hz | channels={ctx.channel_names or 'unknown'} "
          f"| decoding on {using}")

    source = EEGSource(dev=ctx.device, fs=ctx.fs,
                       channel_names=ctx.channel_names,
                       n_trigger_cols=ctx.n_trigger_cols)
    source.start()

    warm = time.time()
    while time.time() - warm < 4.0 and source.filled < ctx.fs * 1.0:
        if ctrl.stop_evt.is_set():
            break
        time.sleep(0.1)
    if source.frames == 0:
        print("[ssvep] WARNING: no EEG received yet. Check that the device is "
              "connected and BHB-EEG Station is streaming.")

    decoder = Decoder(ctx.fs, ctx.notch_hz)
    task = CopyTask(target_text)
    ctx.start_session(n_targets=layout.n_active)

    if not task.active:
        print("[ssvep] free-spelling mode: no ground truth, no accuracy will "
              "be reported. Pass target_text to run a measurable session.")

    ui = SpellerUI(ctx, source, layout, decoder, ch_idx, task, ctrl.stop_evt)

    def _go() -> None:
        try:
            ui.run()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"[ssvep] speller crashed: {exc}")
        finally:
            ctrl.stop_evt.set()
            source.stop()
            metrics = ctx.finish_session(n_targets=layout.n_active)
            report = _session_report(ui.trials, layout.n_active, metrics,
                                     layout.typed, task)
            print(report)
            ctx.export()
            ctx.close()
            ctrl.alive = False
            ctrl.last_result = {
                "typed": layout.typed,
                "trials": len(ui.trials),
                "committed": sum(1 for t in ui.trials if t.committed),
                "metrics": metrics,
                "session_id": ctx.session.session_id if ctx.session else None,
            }

    if block:
        ctrl.alive = True
        ctrl.threads = [None, source.thread]
        _go()
        return {"status": "closed", "message": "Speller closed.",
                "result": ctrl.last_result}

    th = threading.Thread(target=_go, daemon=True)
    ctrl.threads = [th, source.thread]
    ctrl.alive = True
    th.start()

    if task.active:
        msg = (f"The SSVEP speller is open. Spell {target_text!r} by looking at "
               f"the cued box each time. It only types when the match is "
               f"confident. Press Escape to stop.")
    else:
        msg = ("The SSVEP speller is open in free-spelling mode. Look at a box "
               "to select it. No accuracy will be recorded because there is no "
               "target text. Press Escape to close.")
    return {"status": "opened", "message": msg}


def stop_speller() -> Dict[str, Any]:
    global _CTRL
    with _CTRL_LOCK:
        if _CTRL is None or not _CTRL.alive:
            return {"status": "not_running", "message": "The speller is not open."}
        _CTRL.stop_evt.set()
    return {"status": "closing", "message": "Closing the SSVEP speller."}


def last_result() -> Optional[Dict[str, Any]]:
    """The result of the most recent session, for the agent to read back."""
    return _CTRL.last_result if _CTRL is not None else None


# ======================================================================
# SECTION 9 -- SELF-TEST
# ======================================================================

class _FakePredictor:
    WORDS = ["THE", "THAT", "THIS", "THINK", "TO", "AND", "APPLE", "ABOUT",
             "AFTER", "GOOD", "GO", "GOING", "GOT", "HELLO", "HELP", "WORLD"]

    def complete(self, prefix: str, k: int = 14) -> List[str]:
        p = prefix.upper()
        return [w for w in self.WORDS if w.startswith(p)][:k]


def _selftest() -> int:
    print("ssvep_speller.py self-test")
    print("-" * 60)
    fails = 0

    # -- THE CRITICAL INVARIANT ---------------------------------------
    lay = Layout(predictor=_FakePredictor())
    before = [(s.index, s.freq) for s in lay.slots]
    lay.apply("T")                       # letter -> word screen
    lay.apply(LBL_BACK)
    lay.apply(LBL_NEXT)                  # page
    after = [(s.index, s.freq) for s in lay.slots]
    ok = before == after
    print(f"  frequency bound to position  : {'ok' if ok else 'FAILED'} "
          f"(unchanged across screen and page switches)")
    fails += (not ok)

    ok = all(lay.slots[i].freq == SLOT_FREQS[i] for i in range(N_SLOTS))
    print(f"  slot i always has SLOT_FREQS[i]: {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- 3 pages, 4 controls on every page ----------------------------
    lay2 = Layout(predictor=None)
    seen, ctrl_ok, sizes = set(), True, []
    for _ in range(lay2.n_pages):
        seen |= set(lay2.page_chars())
        sizes.append(len(lay2.page_chars()))
        ctrl_ok &= [s.label for s in lay2.slots[12:]] == [LBL_NEXT, LBL_BACK, LBL_DEL, LBL_SPACE]
        lay2.apply(LBL_NEXT)
    ok = lay2.n_pages == 3 and seen == set(CHARS) and sizes == [12, 12, 12]
    print(f"  3 pages cover A-Z and 0-9     : {'ok' if ok else 'FAILED'} "
          f"({lay2.n_pages} pages, {sizes})")
    fails += (not ok)
    print(f"  NEXT/BACK/DELETE/SPACE on all : {'ok' if ctrl_ok else 'FAILED'}")
    fails += (not ctrl_ok)

    lay2.apply(LBL_BACK)                 # page 1 -> wraps back to page 3
    ok = lay2.page == 2
    print(f"  BACK turns the page back      : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    ok = all(len(lay2.active()) <= N_SLOTS for _ in range(1))
    print(f"  never exceeds 16 slots        : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- two-screen flow ----------------------------------------------
    lay3 = Layout(predictor=_FakePredictor())
    lay3.apply("T")
    ok = lay3.screen == "word" and "THE" in lay3.candidates
    print(f"  letter T -> word screen       : {'ok' if ok else 'FAILED'} "
          f"({lay3.candidates[:4]})")
    fails += (not ok)

    lay3.apply("THE")
    ok = lay3.typed == "THE " and lay3.screen == "letter" and lay3.prefix == ""
    print(f"  word commit types + clears    : {'ok' if ok else 'FAILED'} "
          f"(typed={lay3.typed!r})")
    fails += (not ok)

    lay4 = Layout(predictor=_FakePredictor())
    lay4.apply("A")
    ok = "APPLE" in lay4.candidates
    print(f"  letter A offers APPLE         : {'ok' if ok else 'FAILED'} "
          f"({lay4.candidates[:4]})")
    fails += (not ok)

    lay5 = Layout(predictor=_FakePredictor())
    lay5.apply("T")
    lay5.apply(LBL_BACK)
    ok = lay5.screen == "letter" and lay5.prefix == "T"
    print(f"  BACK keeps the prefix         : {'ok' if ok else 'FAILED'} "
          f"(prefix={lay5.prefix!r})")
    fails += (not ok)
    lay5.apply("H")
    ok = lay5.prefix == "TH" and "THINK" in lay5.candidates
    print(f"  refining T -> TH narrows list : {'ok' if ok else 'FAILED'} "
          f"({lay5.candidates[:4]})")
    fails += (not ok)

    # -- the honest gate ----------------------------------------------
    fs = 500.0
    dec = Decoder(fs, notch_hz=None)
    n = int(WINDOW_SEC * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    freqs = list(SLOT_FREQS[:8])

    clean = np.column_stack([
        3.0 * np.sin(2 * np.pi * freqs[3] * t) + rng.normal(0, 1.0, n)
        for _ in range(4)])
    r = dec.decide(clean, freqs)
    ok = r["index"] == 3 and r["committed"]
    print(f"  strong signal -> committed    : {'ok' if ok else 'FAILED'} "
          f"(picked slot {r['index']}, z={r['z']:.1f})")
    fails += (not ok)

    noise = rng.normal(0, 1.0, (n, 4))
    r = dec.decide(noise, freqs)
    ok = not r["committed"]
    print(f"  pure noise -> rejected        : {'ok' if ok else 'FAILED'} "
          f"({r['reason']})")
    fails += (not ok)

    spike = noise.copy()
    spike[n // 2, :] += 500.0
    r = dec.decide(spike, freqs)
    ok = (not r["committed"]) and "artifact" in r["reason"]
    print(f"  blink artifact -> rejected    : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    r = dec.decide(None, freqs)
    ok = not r["committed"]
    print(f"  no data -> rejected           : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- ground truth --------------------------------------------------
    task = CopyTask("THE CAT")
    lay6 = Layout(predictor=_FakePredictor())
    # "T" lives on the second page, so the correct cue is NEXT first. The task
    # must navigate there rather than cueing a character that is not on screen.
    steps = []
    for _ in range(4):
        c = task.cue(lay6)
        steps.append(c)
        if c == "T":
            break
        lay6.apply(c)
    ok = steps[-1] == "T" and all(x in (LBL_NEXT, "T") for x in steps)
    print(f"  copy task navigates to a char : {'ok' if ok else 'FAILED'} "
          f"(cues {steps})")
    fails += (not ok)

    act = lay6.apply("T")
    task.advance(act)
    cue = task.cue(lay6)
    ok = cue == "THE"
    print(f"  cues the whole word when shown: {'ok' if ok else 'FAILED'} ({cue})")
    fails += (not ok)

    act = lay6.apply("THE")
    task.advance(act)
    ok = task.pos == 4 and lay6.typed == "THE "
    print(f"  word advances ground truth    : {'ok' if ok else 'FAILED'} "
          f"(pos={task.pos}, typed={lay6.typed!r})")
    fails += (not ok)

    free = CopyTask("")
    ok = (not free.active) and free.cue(lay6) is None
    print(f"  free spelling has no cue      : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- selections per character -------------------------------------
    lay7 = Layout(predictor=_FakePredictor())
    t7 = CopyTask("THE APPLE")
    n_sel = 0
    for _ in range(40):
        if t7.done:
            break
        c = t7.cue(lay7)
        if c is None:
            break
        act = lay7.apply(c)
        t7.advance(act)
        n_sel += 1
    chars = len(t7.target)
    ok = t7.done and n_sel < chars
    print(f"  predictive beats 1 sel/char   : {'ok' if ok else 'FAILED'} "
          f"({n_sel} selections for {chars} characters = "
          f"{n_sel / chars:.2f}/char, typed {lay7.typed!r})")
    fails += (not ok)

    lay8 = Layout(predictor=None)
    t8 = CopyTask("THE APPLE")
    n8 = 0
    for _ in range(60):
        if t8.done:
            break
        c = t8.cue(lay8)
        if c is None:
            break
        t8.advance(lay8.apply(c))
        n8 += 1
    print(f"  plain condition for comparison: {n8} selections "
          f"({n8 / chars:.2f}/char) -> prediction saves "
          f"{(n8 - n_sel) / n8:.0%}")

    print("-" * 60)
    print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECK(S) FAILED")
    return 0 if fails == 0 else 1


_USAGE = """\
ssvep_speller.py -- SSVEP speller with predictive spelling

  python ssvep_speller.py --selftest
      Run the layout, decoder and ground-truth checks. No hardware needed.

  python ssvep_speller.py --copy "HELLO WORLD" [SUBJECT]
      Copy-spelling session. Records ground truth, accuracy and ITR.

  python ssvep_speller.py --plain "HELLO WORLD" [SUBJECT]
      Same, with word prediction disabled (the control condition).

  python ssvep_speller.py --free
      Free spelling. No ground truth, no accuracy reported.

  python ssvep_speller.py --layout
      Print the slot / frequency map and exit.
"""


def main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(_USAGE)
        return 0
    cmd = argv[1]

    if cmd == "--selftest":
        return _selftest()

    if cmd == "--layout":
        lay = Layout(predictor=None)
        print(f"{N_SLOTS} slots, {GRID_COLS} columns, "
              f"{lay.n_pages} letter page(s)")
        print(f"{'slot':<6}{'Hz':<8}label")
        for s in lay.slots:
            print(f"{s.index:<6}{s.freq:<8.1f}{s.label or '-'}")
        print("\nFrequency is bound to the slot index and never to the label.")
        return 0

    if cmd in ("--copy", "--plain"):
        if len(argv) < 3:
            print(_USAGE)
            return 1
        text = argv[2]
        subject = argv[3] if len(argv) > 3 else "S00"
        print(f"Copy-spelling {text!r} as subject {subject}. "
              f"Make sure BHB-EEG Station is running and the device is connected.")
        r = run_speller(bhb=None, block=True, subject_id=subject,
                        target_text=text,
                        condition="plain" if cmd == "--plain" else "predictive")
        print(json.dumps(r.get("result") or r, default=str, indent=2))
        return 0

    if cmd == "--free":
        print("Free spelling: no accuracy will be recorded.")
        r = run_speller(bhb=None, block=True, target_text="")
        print(json.dumps(r.get("result") or r, default=str, indent=2))
        return 0

    print(_USAGE)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))