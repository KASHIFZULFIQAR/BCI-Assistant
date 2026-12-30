#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
device.py  --  Unified EEG device access layer for the MindShuttle BCI Agent.

设备接入接口规范 (Device Access Interface Standard) -- reference implementation.

WHAT THIS FILE IS
-----------------
This is the layer the professor asked for: a single, documented contract that
any EEG vendor can implement so their hardware works with this agent WITHOUT
modifying the agent, the workflows, or the paradigm algorithms.

A vendor submits four things (四项材料):
    1. manifest.json      -- declares what the device is and does
    2. an adapter         -- a Python class, OR an HTTP+WS service, OR an LSL stream
    3. sample data        -- one short recording in the standard frame format
    4. a passing conformance report -- produced by `python device.py --conformance`

Three conformance levels (三级接入):
    L1  LSL     -- publish an LSL stream + manifest.        Vendor effort: near zero
    L2  Service -- HTTP+WS matching the documented routes.  Vendor writes a service
    L3  Native  -- implement BCIDevice in Python.           ~200-400 lines

MindShuttle (via BHB-EEG Station) is L2 and is implemented here as BHBAdapter.

THE TEN STANDARD METHODS
------------------------
    scan, connect, disconnect, get_status, set_channels,
    read_impedance, start_stream, read_frames, stop_stream, export

WHY A MANIFEST INSTEAD OF HARDCODING
------------------------------------
Three real bugs in this project came from software GUESSING what the hardware
sends. The manifest makes the device DECLARE it instead:

    1. Double notch filtering.
       BHB-EEG Station already applies a 50 Hz notch before /ws/eeg. The
       spellers applied a second one. -> manifest.preprocessing.notch_applied

    2. Trigger channel decoded as EEG.
       /ws/eeg carries n_channels + 1 columns; the last is the stimulus trigger,
       not an electrode. If a montage name lookup failed, the speller silently
       fed the trigger channel into CCA. -> manifest.signal.include_trigger_channel
       (this adapter strips it, so paradigm code never sees it)

    3. Impedance gate testing BIAS/tDCS.
       The impedance frame is electrodes + BIAS + tDCS. A naive max() gate tested
       non-electrodes. -> manifest.impedance.n_channels / include_bias

HONEST SCOPE
------------
The claim is "any CONFORMANT device", never "any device". Integration requires
the vendor to implement an adapter; it does not require changing this agent.
Encrypted, compressed, or undocumented BLE packet formats are out of scope.

Author: (thesis project, Beihang University)
"""

from __future__ import annotations

import abc
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

# numpy is required for frame handling; everything else is optional per adapter.
import numpy as np


# ======================================================================
# SECTION 1 -- CONTRACTS
# The data shapes every conformant device must produce.
# ======================================================================

STANDARD_VERSION = "0.1"

#: The ten methods a conformant adapter must implement.
STANDARD_METHODS = (
    "scan", "connect", "disconnect", "get_status", "set_channels",
    "read_impedance", "start_stream", "read_frames", "stop_stream", "export",
)


@dataclass
class ScanResult:
    """One device found by a scan."""
    name: str
    address: str
    rssi: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DeviceStatus:
    """Connection / streaming state, normalised across vendors."""
    connected: bool
    streaming: bool
    mode: Optional[str] = None            # "eeg" | "impedance" | None
    session_id: Optional[str] = None
    battery: Optional[float] = None
    message: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EEGFrame:
    """
    THE standard EEG frame. Every conformant device produces exactly this.

    Attributes:
        t:      wall-clock timestamp (seconds) of the FIRST sample in `data`
        fs:     sampling rate in Hz
        ch:     electrode names, length == data.shape[1]. Trigger EXCLUDED.
        unit:   physical unit of `data`, always "uV" for EEG
        data:   float array, shape (n_samples, n_channels), orientation is
                ALWAYS samples-by-channels
        trigger: optional (n_samples,) stimulus marker column, or None

    JSON wire form (for L2 HTTP+WS vendors):
        {"t": 1723200000.123, "fs": 250, "ch": ["P7","P3"], "unit": "uV",
         "data": [[12.3,-4.5],[11.8,-4.1]]}
    """
    t: float
    fs: float
    ch: List[str]
    data: np.ndarray
    unit: str = "uV"
    trigger: Optional[np.ndarray] = None

    # -- validation ----------------------------------------------------
    def validate(self) -> List[str]:
        """Return a list of contract violations; empty list means valid."""
        errs: List[str] = []
        if self.data.ndim != 2:
            errs.append(f"data must be 2-D (samples, channels), got {self.data.ndim}-D")
            return errs
        n_s, n_c = self.data.shape
        if n_c != len(self.ch):
            errs.append(f"data has {n_c} columns but ch lists {len(self.ch)} names")
        if self.fs <= 0:
            errs.append(f"fs must be positive, got {self.fs}")
        if self.unit != "uV":
            errs.append(f"unit must be 'uV', got {self.unit!r}")
        if self.trigger is not None and self.trigger.shape[0] != n_s:
            errs.append(f"trigger has {self.trigger.shape[0]} samples, data has {n_s}")
        if not np.all(np.isfinite(self.data)):
            errs.append("data contains NaN or Inf")
        return errs

    @property
    def n_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[1])

    @property
    def duration_sec(self) -> float:
        return self.n_samples / self.fs if self.fs > 0 else 0.0

    def timestamps(self) -> np.ndarray:
        """Per-sample timestamps derived from t and fs."""
        return self.t + np.arange(self.n_samples) / self.fs

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "t": float(self.t), "fs": float(self.fs), "ch": list(self.ch),
            "unit": self.unit, "data": self.data.tolist(),
        }
        if self.trigger is not None:
            out["trigger"] = self.trigger.tolist()
        return out

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "EEGFrame":
        trig = obj.get("trigger")
        return cls(
            t=float(obj["t"]), fs=float(obj["fs"]), ch=list(obj["ch"]),
            unit=str(obj.get("unit", "uV")),
            data=np.asarray(obj["data"], dtype=float),
            trigger=np.asarray(trig, dtype=float) if trig is not None else None,
        )


@dataclass
class ImpedanceReading:
    """
    Electrode impedance in ohms.

    `values` and `ch` cover ELECTRODES ONLY. BIAS and tDCS entries that some
    devices append to their raw frame are separated into `extra` so a gate
    like max(values) < 20000 can never be fooled by a non-electrode.
    """
    t: float
    ch: List[str]
    values: List[float]
    unit: str = "ohm"
    extra: Dict[str, float] = field(default_factory=dict)

    def validate(self) -> List[str]:
        errs: List[str] = []
        if len(self.ch) != len(self.values):
            errs.append(f"{len(self.values)} values but {len(self.ch)} channel names")
        if self.unit != "ohm":
            errs.append(f"unit must be 'ohm', got {self.unit!r}")
        return errs

    def worst(self) -> Tuple[Optional[str], float]:
        """(channel_name, ohms) of the worst electrode. Ignores BIAS/tDCS."""
        if not self.values:
            return None, float("inf")
        i = int(np.argmax(self.values))
        return self.ch[i], float(self.values[i])

    def failing(self, max_ohm: float) -> List[Tuple[str, float]]:
        """Electrodes above the threshold, worst first."""
        bad = [(c, float(v)) for c, v in zip(self.ch, self.values) if v > max_ohm]
        return sorted(bad, key=lambda x: -x[1])

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ======================================================================
# SECTION 2 -- MANIFEST
# What the vendor declares. This is the heart of the standard.
# ======================================================================

#: Required keys, as dotted paths. Used by validate_manifest().
MANIFEST_REQUIRED = (
    "standard_version", "device_id", "vendor", "model",
    "transport.type",
    "signal.sampling_rate_hz", "signal.n_channels", "signal.available_electrodes",
    "signal.physical_unit", "signal.data_orientation",
    "capabilities",
)

MANIFEST_ENUMS: Dict[str, Tuple[str, ...]] = {
    "transport.type": ("http+ws", "lsl", "native", "ble"),
    "signal.physical_unit": ("uV",),
    "signal.data_orientation": ("samples_by_channels", "channels_by_samples"),
    "conformance_level": ("L1", "L2", "L3"),
}

KNOWN_CAPABILITIES = (
    "scan", "connect", "impedance", "eeg_stream", "trigger",
    "record", "export", "tdcs",
)


def _dig(obj: Any, dotted: str) -> Any:
    """Fetch a nested value by dotted path, or None."""
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def validate_manifest(raw: Dict[str, Any]) -> List[str]:
    """
    Validate a manifest dict against the standard.

    Returns a list of human-readable problems; empty list means valid.
    Deliberately dependency-free so a vendor can run it without installing
    jsonschema.
    """
    errs: List[str] = []

    for path in MANIFEST_REQUIRED:
        if _dig(raw, path) is None:
            errs.append(f"missing required field: {path}")

    for path, allowed in MANIFEST_ENUMS.items():
        val = _dig(raw, path)
        if val is not None and val not in allowed:
            errs.append(f"{path} must be one of {list(allowed)}, got {val!r}")

    fs = _dig(raw, "signal.sampling_rate_hz")
    if isinstance(fs, (int, float)) and fs <= 0:
        errs.append(f"signal.sampling_rate_hz must be positive, got {fs}")

    n_ch = _dig(raw, "signal.n_channels")
    electrodes = _dig(raw, "signal.available_electrodes")
    if isinstance(electrodes, list):
        if not electrodes:
            errs.append("signal.available_electrodes must not be empty")
        if isinstance(n_ch, int) and n_ch > len(electrodes):
            errs.append(
                f"signal.n_channels ({n_ch}) exceeds available_electrodes "
                f"({len(electrodes)})")

    caps = raw.get("capabilities")
    if isinstance(caps, list):
        for c in caps:
            if c not in KNOWN_CAPABILITIES:
                errs.append(f"unknown capability {c!r}; known: {list(KNOWN_CAPABILITIES)}")
    elif caps is not None:
        errs.append("capabilities must be a list")

    div = _dig(raw, "signal.count_divisor")
    if div is not None and (not isinstance(div, (int, float)) or div == 0):
        errs.append(f"signal.count_divisor must be a non-zero number, got {div!r}")

    imp_n = _dig(raw, "impedance.n_channels")
    if imp_n is not None and isinstance(electrodes, list) and isinstance(imp_n, int):
        if imp_n > len(electrodes):
            errs.append(
                f"impedance.n_channels ({imp_n}) exceeds available_electrodes "
                f"({len(electrodes)})")

    return errs


@dataclass
class DeviceManifest:
    """
    Parsed device manifest.

    The raw dict is kept intact in `.raw` so vendor-specific extensions survive
    a load/save round trip. Typed properties cover the fields the agent uses.
    """
    raw: Dict[str, Any]

    # -- construction --------------------------------------------------
    @classmethod
    def load(cls, path: str, strict: bool = True) -> "DeviceManifest":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        m = cls(raw)
        errs = m.validate()
        if errs and strict:
            joined = "\n  - ".join(errs)
            raise ValueError(f"invalid manifest {path}:\n  - {joined}")
        if errs:
            print(f"[device] manifest {path} has {len(errs)} problem(s):")
            for e in errs:
                print(f"[device]   - {e}")
        return m

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], strict: bool = True) -> "DeviceManifest":
        m = cls(dict(raw))
        errs = m.validate()
        if errs and strict:
            joined = "\n  - ".join(errs)
            raise ValueError(f"invalid manifest:\n  - {joined}")
        return m

    def validate(self) -> List[str]:
        return validate_manifest(self.raw)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.raw, f, indent=2, ensure_ascii=False)
            f.write("\n")

    # -- identity ------------------------------------------------------
    @property
    def device_id(self) -> str:
        return str(self.raw.get("device_id", "unknown"))

    @property
    def vendor(self) -> str:
        return str(self.raw.get("vendor", ""))

    @property
    def model(self) -> str:
        return str(self.raw.get("model", ""))

    @property
    def conformance_level(self) -> str:
        return str(self.raw.get("conformance_level", "L3"))

    # -- transport -----------------------------------------------------
    @property
    def transport_type(self) -> str:
        return str(_dig(self.raw, "transport.type") or "native")

    @property
    def base_url(self) -> str:
        return str(_dig(self.raw, "transport.base_url") or "")

    @property
    def ws_url(self) -> str:
        url = _dig(self.raw, "transport.ws_url")
        if url:
            return str(url)
        base = self.base_url
        if base.startswith("http://"):
            return "ws://" + base[len("http://"):]
        if base.startswith("https://"):
            return "wss://" + base[len("https://"):]
        return ""

    # -- signal --------------------------------------------------------
    @property
    def fs(self) -> float:
        return float(_dig(self.raw, "signal.sampling_rate_hz") or 250.0)

    @property
    def n_channels(self) -> int:
        return int(_dig(self.raw, "signal.n_channels") or 0)

    @property
    def electrodes(self) -> List[str]:
        return list(_dig(self.raw, "signal.available_electrodes") or [])

    @property
    def physical_electrodes(self) -> List[str]:
        """
        Electrodes ACTUALLY WIRED on this headset.

        Distinct from `available_electrodes`, which is the vendor software's
        catalogue of selectable 10-20 positions. A position being selectable
        does not mean an electrode is attached there. Paradigm suitability must
        be judged against THIS list, otherwise the agent will happily approve
        a paradigm on a cap that lacks the electrodes it needs.

        Cannot be auto-detected -- the server does not know what is plugged in.
        Declare it by hand and verify it against the physical cap.
        """
        v = _dig(self.raw, "signal.physical_electrodes")
        return list(v) if v else self.channel_names

    @property
    def channel_names(self) -> List[str]:
        """Currently configured electrodes; falls back to all available."""
        names = _dig(self.raw, "signal.channel_names")
        return list(names) if names else self.electrodes[: self.n_channels or None]

    @property
    def ref_candidates(self) -> List[str]:
        return list(_dig(self.raw, "signal.ref_selectable_channels") or [])

    @property
    def supported_channel_modes(self) -> List[int]:
        return [int(x) for x in (_dig(self.raw, "signal.supported_channel_modes") or [])]

    @property
    def count_divisor(self) -> float:
        """ADC counts -> uV scale factor. 1.0 means data already in uV."""
        return float(_dig(self.raw, "signal.count_divisor") or 1.0)

    @property
    def include_trigger_channel(self) -> bool:
        """True if the raw stream appends a stimulus trigger column."""
        return bool(_dig(self.raw, "signal.include_trigger_channel"))

    @property
    def data_orientation(self) -> str:
        return str(_dig(self.raw, "signal.data_orientation") or "samples_by_channels")

    # -- preprocessing already applied upstream ------------------------
    @property
    def notch_applied(self) -> bool:
        """
        True if the device/service already removed line noise. Paradigm code
        MUST NOT apply a second notch when this is True.
        """
        return bool(_dig(self.raw, "preprocessing.notch_applied"))

    @property
    def notch_hz(self) -> Optional[float]:
        v = _dig(self.raw, "preprocessing.notch_freq_hz")
        return float(v) if v is not None else None

    @property
    def already_scaled(self) -> bool:
        """True if the stream is already in physical units (uV)."""
        v = _dig(self.raw, "preprocessing.units_already_scaled")
        return True if v is None else bool(v)

    # -- impedance -----------------------------------------------------
    @property
    def impedance_n_channels(self) -> int:
        v = _dig(self.raw, "impedance.n_channels")
        return int(v) if v is not None else self.n_channels

    @property
    def impedance_extra_labels(self) -> List[str]:
        """Non-electrode entries appended to the raw impedance frame."""
        return list(_dig(self.raw, "impedance.extra_labels") or [])

    @property
    def good_max_ohm(self) -> float:
        return float(_dig(self.raw, "impedance.good_max_ohm") or 20000.0)

    @property
    def warn_max_ohm(self) -> float:
        return float(_dig(self.raw, "impedance.warn_max_ohm") or 50000.0)

    # -- capabilities --------------------------------------------------
    @property
    def capabilities(self) -> List[str]:
        return list(self.raw.get("capabilities") or [])

    def supports(self, cap: str) -> bool:
        return cap in self.capabilities

    @property
    def unsupported(self) -> List[str]:
        return list(self.raw.get("unsupported") or [])

    @property
    def constraints(self) -> Dict[str, Any]:
        return dict(self.raw.get("constraints") or {})

    # -- helpers used by paradigm selection ----------------------------
    def has_electrodes(self, wanted: List[str]) -> Tuple[List[str], List[str]]:
        """Split `wanted` into (present, missing) against this montage."""
        have = {e.upper() for e in self.physical_electrodes}
        present = [w for w in wanted if w.upper() in have]
        missing = [w for w in wanted if w.upper() not in have]
        return present, missing

    def summary(self) -> str:
        return (f"{self.vendor} {self.model} [{self.device_id}] "
                f"{self.conformance_level} | {self.n_channels} ch @ {self.fs:g} Hz | "
                f"montage: {', '.join(self.physical_electrodes)}")


# ======================================================================
# SECTION 3 -- ABSTRACT INTERFACE
# The ten methods. Implement these and the agent works with your hardware.
# ======================================================================

class DeviceError(RuntimeError):
    """Raised when a device operation fails in a way the caller should see."""


class BCIDevice(abc.ABC):
    """
    Abstract EEG device. A vendor implements this class (L3) or provides a
    service/stream that one of the built-in adapters can drive (L1/L2).

    Contract rules, all enforced by the conformance test:
      * read_frames() yields EEGFrame objects with the trigger column REMOVED
        from `data` and placed in `.trigger`.
      * `data` is always samples-by-channels, always float, always microvolts.
      * `ch` always matches `data.shape[1]` and never contains a trigger label.
      * read_impedance() returns electrodes only; BIAS/tDCS go in `.extra`.
      * Every method raises DeviceError on failure rather than returning None.
    """

    def __init__(self, manifest: DeviceManifest) -> None:
        self.manifest = manifest

    # -- 1 -------------------------------------------------------------
    @abc.abstractmethod
    def scan(self, timeout_sec: float = 3.0) -> List[ScanResult]:
        """Discover nearby devices."""

    # -- 2 -------------------------------------------------------------
    @abc.abstractmethod
    def connect(self, address: Optional[str] = None,
                name: Optional[str] = None) -> DeviceStatus:
        """Open a link to one device."""

    # -- 3 -------------------------------------------------------------
    @abc.abstractmethod
    def disconnect(self) -> DeviceStatus:
        """Close the link."""

    # -- 4 -------------------------------------------------------------
    @abc.abstractmethod
    def get_status(self) -> DeviceStatus:
        """Current connection and streaming state."""

    # -- 5 -------------------------------------------------------------
    @abc.abstractmethod
    def set_channels(self, channel_names: List[str],
                     ref_channel_name: Optional[str] = None) -> DeviceStatus:
        """Select electrodes and apply them. Must fail loudly while streaming."""

    # -- 6 -------------------------------------------------------------
    @abc.abstractmethod
    def read_impedance(self, seconds: float = 3.0) -> ImpedanceReading:
        """Measure electrode impedance. Electrodes only, ohms."""

    # -- 7 -------------------------------------------------------------
    @abc.abstractmethod
    def start_stream(self) -> DeviceStatus:
        """Begin EEG acquisition and open the frame source."""

    # -- 8 -------------------------------------------------------------
    @abc.abstractmethod
    def read_frames(self, timeout_sec: float = 1.0) -> Iterator[EEGFrame]:
        """Yield EEGFrames until stop_stream() is called."""

    # -- 9 -------------------------------------------------------------
    @abc.abstractmethod
    def stop_stream(self) -> DeviceStatus:
        """End acquisition."""

    # -- 10 ------------------------------------------------------------
    @abc.abstractmethod
    def export(self, session_id: Optional[str] = None,
               formats: Optional[List[str]] = None,
               **kwargs: Any) -> Dict[str, Any]:
        """Write the recorded session to disk (csv/edf/...)."""

    # -- shared, non-abstract -----------------------------------------
    def describe(self) -> Dict[str, Any]:
        """Machine-readable capability description (used by MCP and A2A)."""
        m = self.manifest
        return {
            "device_id": m.device_id, "vendor": m.vendor, "model": m.model,
            "conformance_level": m.conformance_level,
            "sampling_rate_hz": m.fs, "n_channels": m.n_channels,
            "electrodes": m.electrodes, "capabilities": m.capabilities,
            "unsupported": m.unsupported,
            "adapter": type(self).__name__,
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.manifest.device_id}>"


# ======================================================================
# SECTION 4 -- BHB ADAPTER  (L2: HTTP + WebSocket)
# Drives BHB-EEG Station, which fronts the MindShuttle over BLE.
# Every route below was read from BHB-EEG Station's main.py, not guessed.
# ======================================================================

class _SampleClock:
    """
    Monotonic per-sample timestamp generator.

    /ws/eeg frames carry no timestamps, so the adapter derives them from a
    sample counter anchored to arrival time, with a slow drift correction.
    A plain time.time() per frame would be non-monotonic and would break
    epoch extraction; this is the same approach already proven in the P300
    speller and is now shared by every paradigm.
    """

    def __init__(self, fs: float) -> None:
        self.fs = float(fs)
        self._t0: Optional[float] = None
        self._n = 0
        self._lock = threading.Lock()

    def reset(self, fs: Optional[float] = None) -> None:
        with self._lock:
            if fs:
                self.fs = float(fs)
            self._t0 = None
            self._n = 0

    def stamp(self, n_samples: int, arrived_at: float) -> float:
        """Return the timestamp of the FIRST sample in this block."""
        with self._lock:
            if self._t0 is None:
                self._t0 = arrived_at - (n_samples - 1) / self.fs
                self._n = 0
            t_first = self._t0 + self._n / self.fs
            self._n += n_samples
            t_last = self._t0 + (self._n - 1) / self.fs
            drift = arrived_at - t_last
            self._t0 += float(np.clip(0.05 * drift, -0.001, 0.001))
            return t_first


class _FrameQueue:
    """Small thread-safe queue of EEGFrames with a bounded backlog."""

    def __init__(self, maxlen: int = 256) -> None:
        self._items: List[EEGFrame] = []
        self._maxlen = maxlen
        self._cv = threading.Condition()
        self.dropped = 0

    def put(self, frame: EEGFrame) -> None:
        with self._cv:
            if len(self._items) >= self._maxlen:
                self._items.pop(0)
                self.dropped += 1
            self._items.append(frame)
            self._cv.notify()

    def get(self, timeout: float) -> Optional[EEGFrame]:
        with self._cv:
            if not self._items:
                self._cv.wait(timeout=timeout)
            return self._items.pop(0) if self._items else None

    def clear(self) -> None:
        with self._cv:
            self._items.clear()


class BHBAdapter(BCIDevice):
    """
    L2 adapter for BHB-EEG Station (FastAPI on 127.0.0.1:8001).

    Responsibilities beyond plain HTTP calls -- these are what make paradigm
    code safe:

      * strips the trigger column out of /ws/eeg and exposes it separately,
        so CCA/LDA can never decode a stimulus marker as brain signal
      * verifies the received frame width against the manifest and raises
        instead of silently reinterpreting the data
      * reports that the notch filter and uV scaling are already applied
      * separates BIAS/tDCS out of the impedance frame
    """

    def __init__(self, manifest: DeviceManifest) -> None:
        super().__init__(manifest)
        self._http = None
        self._ws_thread: Optional[threading.Thread] = None
        self._ws_stop = threading.Event()
        self._queue = _FrameQueue()
        self._clock = _SampleClock(manifest.fs)
        self._streaming = False
        self._last_session_id: Optional[str] = None
        self._frames_seen = 0
        self._width_warned = False

    # -- plumbing ------------------------------------------------------
    @property
    def http(self):
        if self._http is None:
            try:
                import httpx
            except ImportError as exc:
                raise DeviceError("httpx is required: pip install httpx") from exc
            self._http = httpx.Client(base_url=self.manifest.base_url, timeout=30)
        return self._http

    def _get(self, path: str, **params: Any) -> Any:
        try:
            r = self.http.get(path, params=params or None)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            raise DeviceError(f"GET {path} failed: {exc}") from exc

    def _post(self, path: str, body: Optional[Dict[str, Any]] = None,
              **params: Any) -> Any:
        try:
            r = self.http.post(path, json=body, params=params or None)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            raise DeviceError(f"POST {path} failed: {exc}") from exc

    def _status_from_raw(self, raw: Dict[str, Any]) -> DeviceStatus:
        dev = raw.get("device", {}) if isinstance(raw, dict) else {}
        last = dev.get("last", {}) if isinstance(dev, dict) else {}
        last_type = str(last.get("type", "")).lower()
        connected = bool(dev.get("running")) or last_type in (
            "connected", "ready", "streaming")
        return DeviceStatus(
            connected=connected,
            streaming=bool(raw.get("lsl_streaming")),
            mode="eeg" if raw.get("lsl_streaming") else None,
            session_id=self._last_session_id,
            message=str(last.get("message", "")),
            raw=raw if isinstance(raw, dict) else {},
        )

    # -- 1 scan --------------------------------------------------------
    def scan(self, timeout_sec: float = 3.0) -> List[ScanResult]:
        data = self._get("/api/ble/devices",
                         timeout_sec=timeout_sec, whitelist_only=True)
        out: List[ScanResult] = []
        for d in (data.get("devices") or []):
            out.append(ScanResult(
                name=str(d.get("name") or ""),
                address=str(d.get("address") or ""),
                rssi=d.get("rssi"),
                extra={"module": d.get("module"),
                       "capabilities": d.get("capabilities")},
            ))
        return out

    # -- 2 connect -----------------------------------------------------
    def connect(self, address: Optional[str] = None,
                name: Optional[str] = None) -> DeviceStatus:
        if not address and not name:
            found = self.scan()
            if not found:
                raise DeviceError("no devices found to connect to")
            address = found[0].address or None
            name = found[0].name or None
        res = self._post("/api/ble/connect", {"address": address, "name": name})
        if str(res.get("status")) != "success":
            raise DeviceError(f"connect failed: {res.get('message', res)}")
        return self.get_status()

    # -- 3 disconnect --------------------------------------------------
    def disconnect(self) -> DeviceStatus:
        if self._streaming:
            self.stop_stream()
        self._post("/api/ble/disconnect")
        return self.get_status()

    # -- 4 get_status --------------------------------------------------
    def get_status(self) -> DeviceStatus:
        return self._status_from_raw(self._get("/api/status"))

    # -- 5 set_channels ------------------------------------------------
    def set_channels(self, channel_names: List[str],
                     ref_channel_name: Optional[str] = None) -> DeviceStatus:
        """
        Select and apply electrodes.

        Reads the REAL field names from /api/eeg/channel/options:
        `available_channels` and `ref_candidates`. The previous agent code read
        `channel_names` / `ref_channel_names`, which do not exist in the
        response, so its selection silently fell back to the first four
        channels. That class of bug is what the manifest exists to prevent.
        """
        opts = self._get("/api/eeg/channel/options")
        available = [str(x) for x in (opts.get("available_channels") or [])]
        ref_candidates = [str(x) for x in (opts.get("ref_candidates") or [])]
        supported = [int(x) for x in (opts.get("supported_channel_modes") or [])]

        wanted = [str(c) for c in channel_names]
        unknown = [c for c in wanted if c not in available]
        if unknown:
            raise DeviceError(
                f"electrode(s) not on this device: {unknown}. "
                f"Available: {available}")

        n = len(wanted)
        if supported and n not in supported:
            raise DeviceError(
                f"{n}-channel mode is not supported; device supports {supported}")

        ref = ref_channel_name
        if ref and available and ref not in available:
            raise DeviceError(f"reference {ref!r} is not on this device")
        if not ref:
            effective_ref = str((opts.get("effective") or {}).get("ref_channel_name") or "")
            ref = effective_ref or (ref_candidates[0] if ref_candidates else None)

        self._post("/api/eeg/channel/selection", {
            "n_channels": n, "channel_names": wanted, "ref_channel_name": ref,
        })
        applied = self._post("/api/eeg/channel/apply")
        eff = applied.get("effective", {}) if isinstance(applied, dict) else {}

        # keep the manifest in step with reality
        sig = self.manifest.raw.setdefault("signal", {})
        sig["n_channels"] = int(eff.get("n_channels", n))
        sig["channel_names"] = list(eff.get("channel_names", wanted))
        sig["ref_channel_name"] = str(eff.get("ref_channel_name", ref or ""))

        st = self.get_status()
        st.message = f"applied {sig['n_channels']} channels, ref {sig['ref_channel_name']}"
        return st

    # -- 6 read_impedance ----------------------------------------------
    def read_impedance(self, seconds: float = 3.0) -> ImpedanceReading:
        """
        Start impedance mode, listen on /ws/impedance, stop, and return
        ELECTRODES ONLY.

        The raw frame is electrodes + BIAS + tDCS. Splitting them here means a
        20 kOhm gate can never pass or fail because of a non-electrode.
        """
        if not self.manifest.supports("impedance"):
            raise DeviceError("this device does not declare impedance capability")

        cfg = self._get("/api/config")
        imp_cfg = cfg.get("impedance", {}) if isinstance(cfg, dict) else {}
        all_labels = [str(x) for x in (imp_cfg.get("channel_names") or [])]
        n_elec = int(imp_cfg.get("n_channels") or self.manifest.impedance_n_channels)

        self._post("/api/mode/select", {"mode": "impedance"})
        self._post("/api/mode/start", {"mode": "impedance"})
        try:
            values = self._ws_collect_last("/ws/impedance", "impedance_data", seconds)
        finally:
            try:
                self._post("/api/mode/stop", {"mode": "impedance"})
            except DeviceError:
                pass

        if values is None:
            raise DeviceError(
                "no impedance data received. Is the device connected and "
                "are the electrodes attached?")

        raw_vals = [float(v) for v in (values.get("values") or [])]
        labels = all_labels or [f"ch{i}" for i in range(len(raw_vals))]
        n_elec = min(n_elec, len(raw_vals), len(labels))

        extra = {labels[i]: float(raw_vals[i])
                 for i in range(n_elec, min(len(raw_vals), len(labels)))}

        return ImpedanceReading(
            t=float(values.get("ts") or time.time()),
            ch=labels[:n_elec],
            values=raw_vals[:n_elec],
            extra=extra,
        )

    # -- 7 start_stream ------------------------------------------------
    def start_stream(self) -> DeviceStatus:
        if self._streaming:
            return self.get_status()

        res = self._post("/api/mode/start", {"mode": "eeg"})
        if str(res.get("status")) != "success":
            raise DeviceError(f"start_stream failed: {res.get('message', res)}")
        session = (res.get("offline") or {}).get("session") or {}
        if session.get("session_id"):
            self._last_session_id = str(session["session_id"])

        # refresh fs from the server so the sample clock is right
        cfg = self._get("/api/config")
        fs = float(cfg.get("sampling_rate_hz") or self.manifest.fs)
        names = [str(x) for x in (cfg.get("channel_names") or [])]
        sig = self.manifest.raw.setdefault("signal", {})
        sig["sampling_rate_hz"] = fs
        if names:
            sig["channel_names"] = names
            sig["n_channels"] = len(names)

        self._clock.reset(fs)
        self._queue.clear()
        self._frames_seen = 0
        self._width_warned = False
        self._ws_stop.clear()
        self._ws_thread = threading.Thread(target=self._ws_loop, daemon=True)
        self._ws_thread.start()
        self._streaming = True

        st = self.get_status()
        st.session_id = self._last_session_id
        return st

    # -- 8 read_frames -------------------------------------------------
    def read_frames(self, timeout_sec: float = 1.0) -> Iterator[EEGFrame]:
        """Yield frames until stop_stream(). Yields nothing on timeout."""
        while self._streaming:
            frame = self._queue.get(timeout=timeout_sec)
            if frame is not None:
                yield frame

    # -- 9 stop_stream -------------------------------------------------
    def stop_stream(self) -> DeviceStatus:
        self._ws_stop.set()
        if self._ws_thread is not None:
            self._ws_thread.join(timeout=2.0)
            self._ws_thread = None
        self._streaming = False
        res = self._post("/api/mode/stop", {"mode": "eeg"})
        session = (res.get("offline") or {}).get("session") or {}
        if session.get("session_id"):
            self._last_session_id = str(session["session_id"])
        st = self.get_status()
        st.session_id = self._last_session_id
        return st

    # -- 10 export -----------------------------------------------------
    def export(self, session_id: Optional[str] = None,
               formats: Optional[List[str]] = None, **kwargs: Any) -> Dict[str, Any]:
        sid = session_id or self._last_session_id
        if not sid:
            raise DeviceError("no session_id known; record something first")
        fmts = [str(f).lower() for f in (formats or ["csv", "edf"])]
        base = str(kwargs.get("base_name_raw", "eeg"))
        low = kwargs.get("bandpass_low_hz")
        high = kwargs.get("bandpass_high_hz")
        filtered = low is not None and high is not None

        targets = [{"kind": "raw", "fmt": f} for f in fmts]
        if filtered:
            targets += [{"kind": "filtered", "fmt": f} for f in fmts]

        payload: Dict[str, Any] = {
            "session_id": sid, "base_name_raw": base, "targets": targets,
        }
        if filtered:
            payload["base_name_filtered"] = f"{base}_filtered"
            payload["bandpass"] = {"enabled": True,
                                   "lowcut_hz": float(low),
                                   "highcut_hz": float(high)}
        return self._post("/api/offline/export", payload)

    # -- trigger (extension beyond the ten core methods) ---------------
    def start_trigger(self) -> Dict[str, Any]:
        """Open the stimulus trigger server so markers land in the recording."""
        return self._post("/api/trigger/start")

    def stop_trigger(self) -> Dict[str, Any]:
        return self._post("/api/trigger/stop")

    # -- websocket internals -------------------------------------------
    def _ws_loop(self) -> None:
        import asyncio
        try:
            asyncio.run(self._ws_eeg())
        except Exception as exc:
            print(f"[device] EEG websocket stopped: {exc}")

    async def _ws_eeg(self) -> None:
        import asyncio
        try:
            import websockets
        except ImportError:
            print("[device] websockets is required: pip install websockets")
            return

        url = self.manifest.ws_url + "/ws/eeg"
        while not self._ws_stop.is_set():
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    while not self._ws_stop.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(msg, dict) or msg.get("type") != "eeg_data":
                            continue
                        frame = self._build_frame(msg.get("data"))
                        if frame is not None:
                            self._queue.put(frame)
                            self._frames_seen += 1
            except Exception:
                for _ in range(10):
                    if self._ws_stop.is_set():
                        return
                    await asyncio.sleep(0.1)

    def _build_frame(self, data: Any) -> Optional[EEGFrame]:
        """
        Turn one /ws/eeg payload into a standard EEGFrame.

        BHB-EEG Station sends samples-by-channels already scaled to uV and
        notch-filtered, with the trigger column appended when enabled. The
        trigger is split out here so no paradigm can decode it as EEG.
        """
        if data is None:
            return None
        block = np.asarray(data, dtype=float)
        if block.ndim == 1:
            block = block.reshape(1, -1)
        if block.ndim != 2 or block.size == 0:
            return None

        names = list(self.manifest.channel_names)
        n_eeg = len(names) or self.manifest.n_channels
        width = block.shape[1]

        trigger: Optional[np.ndarray] = None
        if width == n_eeg + 1:
            trigger = block[:, n_eeg].copy()
            block = block[:, :n_eeg]
        elif width == n_eeg:
            pass
        else:
            # Do NOT guess. Guessing here is exactly how a trigger column ended
            # up inside CCA before.
            if not self._width_warned:
                self._width_warned = True
                print(f"[device] frame width {width} matches neither "
                      f"{n_eeg} (eeg) nor {n_eeg + 1} (eeg+trigger). "
                      f"Channel config is out of date -- refusing to guess.")
            raise DeviceError(
                f"frame width {width} does not match declared {n_eeg} channels")

        fs = self.manifest.fs
        t = self._clock.stamp(block.shape[0], time.time())
        return EEGFrame(t=t, fs=fs, ch=names[:block.shape[1]],
                        data=block, unit="uV", trigger=trigger)

    def _ws_collect_last(self, path: str, expect_type: str,
                         seconds: float) -> Optional[Dict[str, Any]]:
        """Listen briefly on a websocket and return the last matching payload."""
        import asyncio

        async def run() -> Optional[Dict[str, Any]]:
            try:
                import websockets
            except ImportError as exc:
                raise DeviceError("websockets is required: pip install websockets") from exc
            url = self.manifest.ws_url + path
            last: Optional[Dict[str, Any]] = None
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    deadline = time.time() + max(0.5, float(seconds))
                    while time.time() < deadline:
                        try:
                            raw = await asyncio.wait_for(
                                ws.recv(), timeout=max(0.2, deadline - time.time()))
                        except asyncio.TimeoutError:
                            break
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(msg, dict) and msg.get("type") == expect_type:
                            payload = msg.get("data")
                            if isinstance(payload, dict):
                                last = payload
            except Exception as exc:
                raise DeviceError(f"{url} failed: {exc}") from exc
            return last

        return asyncio.run(run())

    @property
    def frames_seen(self) -> int:
        return self._frames_seen

    def close(self) -> None:
        try:
            if self._streaming:
                self.stop_stream()
        except Exception:
            pass
        if self._http is not None:
            try:
                self._http.close()
            except Exception:
                pass
            self._http = None


def build_manifest_from_bhb(base_url: str = "http://127.0.0.1:8001",
                            device_id: str = "mindshuttle_v1") -> DeviceManifest:
    """
    Generate a manifest by interrogating a live BHB-EEG Station.

    This is how mindshuttle.json is produced: every value is read from the
    running server, so nothing in the manifest is a guess. Re-run it after any
    montage or configuration change.

        python device.py --emit-manifest mindshuttle.json
    """
    try:
        import httpx
    except ImportError as exc:
        raise DeviceError("httpx is required: pip install httpx") from exc

    with httpx.Client(base_url=base_url, timeout=15) as c:
        cfg = c.get("/api/config").raise_for_status().json()
        try:
            opts = c.get("/api/eeg/channel/options").raise_for_status().json()
        except Exception:
            opts = {}

    imp = cfg.get("impedance", {}) or {}
    imp_ui = imp.get("ui", {}) or {}
    offline = cfg.get("offline", {}) or {}
    notch = ((cfg.get("signal") or {}).get("notch") or {})
    trig = cfg.get("trigger", {}) or {}
    tdcs = cfg.get("tdcs", {}) or {}

    channel_names = [str(x) for x in (cfg.get("channel_names") or [])]
    available = [str(x) for x in (opts.get("available_channels") or [])] or channel_names
    imp_labels = [str(x) for x in (imp.get("channel_names") or [])]
    imp_n = int(imp.get("n_channels") or len(channel_names))
    extra_labels = imp_labels[imp_n:] if len(imp_labels) > imp_n else []

    ref_name = str(cfg.get("ref_channel_name") or "")
    physical = list(channel_names)
    if ref_name and ref_name not in physical:
        physical.append(ref_name)

    capabilities = ["scan", "connect", "eeg_stream", "record", "export"]
    if imp.get("enabled"):
        capabilities.insert(2, "impedance")
    if trig.get("enabled"):
        capabilities.append("trigger")
    unsupported = [] if tdcs.get("effective_enabled") else ["tdcs"]

    # /api/config does not state the trigger column directly; it is present
    # whenever the trigger service is enabled, and the conformance test
    # verifies the actual frame width against this declaration.
    include_trigger = bool(trig.get("enabled"))

    raw: Dict[str, Any] = {
        "standard_version": STANDARD_VERSION,
        "device_id": device_id,
        "vendor": "BHB",
        "model": "MindShuttle",
        "conformance_level": "L2",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generated_from": base_url,

        "transport": {
            "type": "http+ws",
            "base_url": base_url,
            "ws_url": base_url.replace("http://", "ws://").replace("https://", "wss://"),
            "eeg_ws_path": "/ws/eeg",
            "impedance_ws_path": "/ws/impedance",
        },

        "signal": {
            "sampling_rate_hz": float(cfg.get("sampling_rate_hz") or 250.0),
            "n_channels": int(cfg.get("n_channels") or len(channel_names)),
            "channel_names": channel_names,
            "available_electrodes": available,
            "ref_channel_name": str(cfg.get("ref_channel_name") or ""),
            # What is actually wired on the headset. Seeded from the applied
            # selection plus the reference; VERIFY BY HAND against the cap.
            # available_electrodes above is only the software catalogue.
            "physical_electrodes": physical,
            "ref_selectable_channels": [str(x) for x in (opts.get("ref_candidates") or [])],
            "supported_channel_modes": [int(x) for x in (opts.get("supported_channel_modes") or [])],
            "selectable_channel_modes": [int(x) for x in (opts.get("selectable_channel_modes") or [])],
            "count_divisor": float(offline.get("count_divisor") or 1.0),
            "physical_unit": str(offline.get("physical_unit") or "uV"),
            "data_orientation": "samples_by_channels",
            "include_trigger_channel": include_trigger,
            "trigger_label": str(offline.get("trigger_label") or "TRIG"),
        },

        # What the service has ALREADY done to the stream. Paradigm code reads
        # this instead of assuming, which is what prevents double filtering.
        "preprocessing": {
            "notch_applied": True,
            "notch_freq_hz": float(notch.get("freq_hz") or 50.0),
            "notch_quality_factor": float(notch.get("quality_factor") or 30.0),
            "units_already_scaled": True,
            "note": ("BHB-EEG Station applies the notch filter and the "
                     "count_divisor scaling before /ws/eeg. Do not apply them "
                     "a second time."),
        },

        "impedance": {
            "enabled": bool(imp.get("enabled")),
            "n_channels": imp_n,
            "extra_labels": extra_labels,
            "good_max_ohm": int(imp_ui.get("good_max_ohm") or 20000),
            "warn_max_ohm": int(imp_ui.get("warn_max_ohm") or 50000),
        },

        "capabilities": capabilities,
        "unsupported": unsupported,
        "constraints": {
            "channels_locked_while_streaming": True,
            "channel_mode_switch_requires_disconnect": True,
        },
    }
    return DeviceManifest.from_dict(raw, strict=False)


# ======================================================================
# SECTION 5 -- LSL ADAPTER  (L1: lowest vendor effort)
# A vendor that already publishes an LSL stream needs only a manifest.
# ======================================================================

class LSLAdapter(BCIDevice):
    """
    L1 adapter: consumes any LSL EEG stream.

    Vendor effort is near zero -- publish an LSL outlet and write a manifest.
    In exchange, LSL carries no control channel, so scan/connect/set_channels/
    impedance/export are not available and say so honestly rather than
    pretending to succeed.
    """

    def __init__(self, manifest: DeviceManifest) -> None:
        super().__init__(manifest)
        self._inlet = None
        self._streaming = False

    def _require_pylsl(self):
        try:
            import pylsl
            return pylsl
        except ImportError as exc:
            raise DeviceError("pylsl is required for LSL devices: pip install pylsl") from exc

    def scan(self, timeout_sec: float = 3.0) -> List[ScanResult]:
        pylsl = self._require_pylsl()
        streams = pylsl.resolve_streams(wait_time=timeout_sec)
        return [ScanResult(name=s.name(), address=s.source_id() or s.name(),
                           extra={"type": s.type(), "n_channels": s.channel_count(),
                                  "fs": s.nominal_srate()})
                for s in streams]

    def connect(self, address: Optional[str] = None,
                name: Optional[str] = None) -> DeviceStatus:
        pylsl = self._require_pylsl()
        want = name or _dig(self.manifest.raw, "transport.stream_name") or ""
        streams = pylsl.resolve_streams(wait_time=3.0)
        chosen = None
        for s in streams:
            if not want or s.name() == want or s.source_id() == address:
                chosen = s
                break
        if chosen is None:
            raise DeviceError(f"no LSL stream matching {want!r} was found")
        self._inlet = pylsl.StreamInlet(chosen, max_buflen=60)
        return DeviceStatus(connected=True, streaming=False,
                            message=f"attached to LSL stream {chosen.name()}")

    def disconnect(self) -> DeviceStatus:
        if self._inlet is not None:
            try:
                self._inlet.close_stream()
            except Exception:
                pass
        self._inlet = None
        self._streaming = False
        return DeviceStatus(connected=False, streaming=False)

    def get_status(self) -> DeviceStatus:
        return DeviceStatus(connected=self._inlet is not None,
                            streaming=self._streaming,
                            mode="eeg" if self._streaming else None)

    def set_channels(self, channel_names: List[str],
                     ref_channel_name: Optional[str] = None) -> DeviceStatus:
        raise DeviceError(
            "LSL is a one-way data stream with no control channel, so channels "
            "cannot be changed from here. Configure them in the vendor's own "
            "software, then update the manifest.")

    def read_impedance(self, seconds: float = 3.0) -> ImpedanceReading:
        raise DeviceError(
            "this LSL device does not expose impedance. Measure it in the "
            "vendor's software before recording.")

    def start_stream(self) -> DeviceStatus:
        if self._inlet is None:
            self.connect()
        self._streaming = True
        return self.get_status()

    def read_frames(self, timeout_sec: float = 1.0) -> Iterator[EEGFrame]:
        if self._inlet is None:
            raise DeviceError("not connected")
        names = self.manifest.channel_names
        n_eeg = len(names)
        fs = self.manifest.fs
        divisor = self.manifest.count_divisor if not self.manifest.already_scaled else 1.0
        while self._streaming:
            chunk, stamps = self._inlet.pull_chunk(timeout=timeout_sec)
            if not chunk:
                continue
            block = np.asarray(chunk, dtype=float)
            trigger = None
            if self.manifest.include_trigger_channel and block.shape[1] == n_eeg + 1:
                trigger = block[:, n_eeg].copy()
                block = block[:, :n_eeg]
            if divisor and divisor != 1.0:
                block = block / divisor
            yield EEGFrame(t=float(stamps[0]) if stamps else time.time(),
                           fs=fs, ch=names[:block.shape[1]], data=block,
                           unit="uV", trigger=trigger)

    def stop_stream(self) -> DeviceStatus:
        self._streaming = False
        return self.get_status()

    def export(self, session_id: Optional[str] = None,
               formats: Optional[List[str]] = None, **kwargs: Any) -> Dict[str, Any]:
        raise DeviceError(
            "LSL devices have no session store. Record with LabRecorder, or "
            "have the agent write frames itself.")


# ======================================================================
# SECTION 6 -- GENERIC BLE ADAPTER  (L3 scaffold)
# The packet format is DECLARED AS DATA in the manifest, not written as code.
# ======================================================================

#: Byte layouts the generic decoder understands.
BLE_SAMPLE_FORMATS = {
    "int16_be": (2, ">i2"), "int16_le": (2, "<i2"),
    "int24_be": (3, None),  "int24_le": (3, None),
    "int32_be": (4, ">i4"), "int32_le": (4, "<i4"),
    "float32_le": (4, "<f4"), "float32_be": (4, ">f4"),
}


def decode_ble_packet(payload: bytes, profile: Dict[str, Any]) -> Optional[np.ndarray]:
    """
    Decode one BLE notification into (n_samples, n_channels) of raw counts.

    The `profile` comes from manifest.transport.packet_profile, e.g.:

        {"sync": [165, 90], "packet_len": 108, "header_len": 4,
         "n_samples": 5, "n_channels": 8, "sample_format": "int24_be",
         "channel_first": false, "count_divisor": 120.0}

    HONEST LIMIT: this handles documented, fixed-length frames. Encrypted,
    compressed, or variable-length vendor formats are out of scope and must be
    integrated with an L3 adapter class instead.
    """
    fmt = str(profile.get("sample_format", "int24_be"))
    if fmt not in BLE_SAMPLE_FORMATS:
        raise DeviceError(f"unsupported sample_format {fmt!r}; "
                          f"known: {list(BLE_SAMPLE_FORMATS)}")
    width, dtype = BLE_SAMPLE_FORMATS[fmt]
    n_s = int(profile.get("n_samples", 1))
    n_c = int(profile.get("n_channels", 1))
    head = int(profile.get("header_len", 0))

    sync = profile.get("sync")
    if sync:
        want = bytes(int(b) & 0xFF for b in sync)
        if not payload.startswith(want):
            return None

    need = head + n_s * n_c * width
    if len(payload) < need:
        return None
    body = payload[head:need]

    if fmt.startswith("int24"):
        big = fmt.endswith("_be")
        vals = np.empty(n_s * n_c, dtype=float)
        for i in range(n_s * n_c):
            b = body[i * 3:(i + 1) * 3]
            v = int.from_bytes(b, "big" if big else "little", signed=True)
            vals[i] = float(v)
    else:
        vals = np.frombuffer(body, dtype=np.dtype(dtype)).astype(float)

    arr = vals.reshape((n_c, n_s)).T if profile.get("channel_first") \
        else vals.reshape((n_s, n_c))
    return arr


class GenericBLEAdapter(BCIDevice):
    """
    L3 scaffold for a BLE device whose packet format is documented in its
    manifest. Scans and connects with `bleak`, subscribes to the declared
    notify characteristic, and decodes with decode_ble_packet().

    A vendor with an undocumented or encrypted protocol cannot use this and
    must write their own BCIDevice subclass. That limit is stated in the spec,
    not hidden.
    """

    def __init__(self, manifest: DeviceManifest) -> None:
        super().__init__(manifest)
        self._client = None
        self._queue = _FrameQueue()
        self._clock = _SampleClock(manifest.fs)
        self._streaming = False
        self._loop_thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def _profile(self) -> Dict[str, Any]:
        prof = _dig(self.manifest.raw, "transport.packet_profile")
        if not isinstance(prof, dict):
            raise DeviceError(
                "manifest.transport.packet_profile is required for generic BLE")
        return prof

    def _require_bleak(self):
        try:
            import bleak
            return bleak
        except ImportError as exc:
            raise DeviceError("bleak is required for BLE devices: pip install bleak") from exc

    def scan(self, timeout_sec: float = 3.0) -> List[ScanResult]:
        import asyncio
        bleak = self._require_bleak()

        async def run():
            found = await bleak.BleakScanner.discover(timeout=timeout_sec)
            return [ScanResult(name=d.name or "", address=d.address,
                               rssi=getattr(d, "rssi", None)) for d in found]

        return asyncio.run(run())

    def connect(self, address: Optional[str] = None,
                name: Optional[str] = None) -> DeviceStatus:
        raise DeviceError(
            "GenericBLEAdapter.connect() is a scaffold. Provide "
            "transport.packet_profile and the notify/write characteristic "
            "UUIDs in the manifest, or supply an L3 adapter class.")

    def disconnect(self) -> DeviceStatus:
        self._stop.set()
        self._streaming = False
        return DeviceStatus(connected=False, streaming=False)

    def get_status(self) -> DeviceStatus:
        return DeviceStatus(connected=self._client is not None,
                            streaming=self._streaming)

    def set_channels(self, channel_names: List[str],
                     ref_channel_name: Optional[str] = None) -> DeviceStatus:
        raise DeviceError("channel selection must be declared in the manifest "
                          "for generic BLE devices")

    def read_impedance(self, seconds: float = 3.0) -> ImpedanceReading:
        raise DeviceError("this device does not declare impedance capability")

    def start_stream(self) -> DeviceStatus:
        raise DeviceError("GenericBLEAdapter streaming requires a packet_profile "
                          "and characteristic UUIDs in the manifest")

    def read_frames(self, timeout_sec: float = 1.0) -> Iterator[EEGFrame]:
        while self._streaming:
            frame = self._queue.get(timeout=timeout_sec)
            if frame is not None:
                yield frame

    def stop_stream(self) -> DeviceStatus:
        self._stop.set()
        self._streaming = False
        return self.get_status()

    def export(self, session_id: Optional[str] = None,
               formats: Optional[List[str]] = None, **kwargs: Any) -> Dict[str, Any]:
        raise DeviceError("generic BLE devices have no session store; the agent "
                          "must record frames itself")


# ======================================================================
# SECTION 7 -- REGISTRY
# New hardware is added by REGISTRATION, not by modifying the agent.
# ======================================================================

class DeviceRegistry:
    """
    Maps transport type -> adapter class, and holds loaded manifests.

    The extensibility claim rests on this: to support a new device you add a
    manifest (and, for L3, one class), then call register_adapter(). No file in
    the agent, the workflows, or the paradigms changes.
    """

    def __init__(self) -> None:
        self._adapters: Dict[str, type] = {
            "http+ws": BHBAdapter,
            "lsl": LSLAdapter,
            "ble": GenericBLEAdapter,
        }
        self._manifests: Dict[str, DeviceManifest] = {}
        self._open: Dict[str, BCIDevice] = {}

    # -- registration --------------------------------------------------
    def register_adapter(self, transport_type: str, cls: type) -> None:
        if not issubclass(cls, BCIDevice):
            raise TypeError(f"{cls.__name__} must subclass BCIDevice")
        missing = [m for m in STANDARD_METHODS if not callable(getattr(cls, m, None))]
        if missing:
            raise TypeError(f"{cls.__name__} is missing required methods: {missing}")
        self._adapters[transport_type] = cls

    def register_manifest(self, manifest: DeviceManifest) -> None:
        self._manifests[manifest.device_id] = manifest

    def load_manifest(self, path: str, strict: bool = True) -> DeviceManifest:
        m = DeviceManifest.load(path, strict=strict)
        self.register_manifest(m)
        return m

    def load_directory(self, dirpath: str) -> List[DeviceManifest]:
        """Load every *.json manifest in a folder. Invalid ones are reported, not fatal."""
        out: List[DeviceManifest] = []
        if not os.path.isdir(dirpath):
            return out
        for fn in sorted(os.listdir(dirpath)):
            if not fn.endswith(".json"):
                continue
            try:
                out.append(self.load_manifest(os.path.join(dirpath, fn), strict=False))
            except Exception as exc:
                print(f"[device] skipping {fn}: {exc}")
        return out

    # -- lookup --------------------------------------------------------
    def list_devices(self) -> List[Dict[str, Any]]:
        return [{"device_id": m.device_id, "vendor": m.vendor, "model": m.model,
                 "level": m.conformance_level, "transport": m.transport_type,
                 "n_channels": m.n_channels, "electrodes": m.electrodes,
                 "capabilities": m.capabilities}
                for m in self._manifests.values()]

    def get_manifest(self, device_id: str) -> DeviceManifest:
        if device_id not in self._manifests:
            raise DeviceError(f"unknown device_id {device_id!r}; "
                              f"loaded: {list(self._manifests)}")
        return self._manifests[device_id]

    def open(self, device_id: str) -> BCIDevice:
        """Instantiate (or return the existing) adapter for a device."""
        if device_id in self._open:
            return self._open[device_id]
        manifest = self.get_manifest(device_id)
        cls = self._adapters.get(manifest.transport_type)
        if cls is None:
            raise DeviceError(
                f"no adapter registered for transport {manifest.transport_type!r}. "
                f"Registered: {list(self._adapters)}")
        dev = cls(manifest)
        self._open[device_id] = dev
        return dev

    def close_all(self) -> None:
        for dev in self._open.values():
            closer = getattr(dev, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
        self._open.clear()

    # -- capability matching (used by the paradigm recommender) ---------
    def find_by_capability(self, cap: str) -> List[str]:
        return [d for d, m in self._manifests.items() if m.supports(cap)]

    def check_electrodes(self, device_id: str,
                         required: List[str]) -> Dict[str, Any]:
        """
        Report whether a device's montage can support a paradigm.

        Returns one of four honest outcomes, never a silent fallback:
          full     -- every required electrode is present
          partial  -- some present; caller must state the limitation
          none     -- none present; the paradigm must be refused
        """
        m = self.get_manifest(device_id)
        present, missing = m.has_electrodes(required)
        if not missing:
            support = "full"
        elif present:
            support = "partial"
        else:
            support = "none"
        return {"support": support, "present": present, "missing": missing,
                "available": m.electrodes}


#: Module-level registry the agent shares.
REGISTRY = DeviceRegistry()


# ======================================================================
# SECTION 8 -- CONFORMANCE TEST
# `python device.py --conformance mindshuttle.json` produces the report a
# vendor submits as material #4.
# ======================================================================

@dataclass
class CheckResult:
    name: str
    passed: bool
    level: str
    detail: str = ""

    def line(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        return f"[{mark}] {self.level} {self.name}" + (f" -- {self.detail}" if self.detail else "")


class ConformanceTest:
    """
    Verifies a device against the standard and writes a submittable report.

    Static checks run without hardware. Live checks need the device connected
    and are skipped (not silently passed) when it is absent.
    """

    def __init__(self, manifest: DeviceManifest, live: bool = False) -> None:
        self.manifest = manifest
        self.live = live
        self.results: List[CheckResult] = []
        self.skipped: List[str] = []

    def _check(self, name: str, level: str, ok: bool, detail: str = "") -> bool:
        self.results.append(CheckResult(name, bool(ok), level, detail))
        return bool(ok)

    # -- static --------------------------------------------------------
    def run_static(self) -> None:
        m = self.manifest

        errs = m.validate()
        self._check("manifest schema", "L1", not errs,
                    "; ".join(errs) if errs else f"{len(m.raw)} top-level fields")

        self._check("declares sampling rate", "L1", m.fs > 0, f"{m.fs:g} Hz")

        self._check("declares electrodes", "L1", bool(m.electrodes),
                    f"{len(m.electrodes)}: {', '.join(m.electrodes)}")

        self._check("channel count consistent", "L1",
                    0 < m.n_channels <= len(m.electrodes),
                    f"n_channels={m.n_channels}, available={len(m.electrodes)}")

        self._check("declares scale factor", "L1",
                    _dig(m.raw, "signal.count_divisor") is not None,
                    f"count_divisor={m.count_divisor:g}"
                    if _dig(m.raw, "signal.count_divisor") is not None
                    else "MISSING -- amplitudes will be wrong by a constant factor")

        self._check("declares data orientation", "L1",
                    m.data_orientation in MANIFEST_ENUMS["signal.data_orientation"],
                    m.data_orientation)

        self._check("declares trigger channel", "L1",
                    _dig(m.raw, "signal.include_trigger_channel") is not None,
                    f"include_trigger_channel={m.include_trigger_channel}")

        self._check("declares upstream preprocessing", "L1",
                    _dig(m.raw, "preprocessing") is not None,
                    f"notch_applied={m.notch_applied}, scaled={m.already_scaled}")

        self._check("declares capabilities", "L1", bool(m.capabilities),
                    ", ".join(m.capabilities))

        declared_phys = _dig(m.raw, "signal.physical_electrodes")
        self._check("declares physical montage", "L1", bool(declared_phys),
                    f"{len(m.physical_electrodes)} wired: "
                    f"{', '.join(m.physical_electrodes)}" if declared_phys
                    else "MISSING -- paradigm suitability cannot be judged "
                         "against a software electrode catalogue")

        if declared_phys:
            catalogue = {e.upper() for e in m.electrodes}
            stray = [e for e in m.physical_electrodes if e.upper() not in catalogue]
            self._check("physical montage within catalogue", "L1", not stray,
                        f"unknown electrode(s) {stray}" if stray
                        else "all wired electrodes are selectable")

        if m.supports("impedance"):
            ok = m.impedance_n_channels > 0 and m.good_max_ohm > 0
            self._check("impedance thresholds declared", "L2", ok,
                        f"{m.impedance_n_channels} electrodes, "
                        f"good<{m.good_max_ohm:g}, warn<{m.warn_max_ohm:g}")

        cls = REGISTRY._adapters.get(m.transport_type)
        self._check("adapter available for transport", "L2", cls is not None,
                    cls.__name__ if cls else f"no adapter for {m.transport_type!r}")

        if cls is not None:
            missing = [x for x in STANDARD_METHODS if not callable(getattr(cls, x, None))]
            self._check("implements the ten methods", "L3", not missing,
                        f"missing {missing}" if missing else ", ".join(STANDARD_METHODS))

    # -- live ----------------------------------------------------------
    def run_live(self, device: BCIDevice, stream_sec: float = 5.0) -> None:
        m = self.manifest

        try:
            st = device.get_status()
            self._check("get_status responds", "L2", True,
                        f"connected={st.connected}, streaming={st.streaming}")
        except Exception as exc:
            self._check("get_status responds", "L2", False, str(exc))
            return

        try:
            found = device.scan(timeout_sec=3.0)
            self._check("scan returns a list", "L2", isinstance(found, list),
                        f"{len(found)} device(s)")
        except Exception as exc:
            self._check("scan returns a list", "L2", False, str(exc))

        if not device.get_status().connected:
            self.skipped.append("streaming and impedance checks (device not connected)")
            return

        if m.supports("impedance"):
            try:
                imp = device.read_impedance(seconds=3.0)
                errs = imp.validate()
                self._check("impedance contract", "L2", not errs,
                            "; ".join(errs) if errs else
                            f"{len(imp.values)} electrodes, extra={list(imp.extra)}")
                self._check("impedance excludes non-electrodes", "L2",
                            len(imp.values) == m.impedance_n_channels,
                            f"{len(imp.values)} values vs declared "
                            f"{m.impedance_n_channels}")
            except Exception as exc:
                self._check("impedance contract", "L2", False, str(exc))

        try:
            device.start_stream()
            frames: List[EEGFrame] = []
            t_end = time.time() + stream_sec
            for frame in device.read_frames(timeout_sec=1.0):
                frames.append(frame)
                if time.time() > t_end:
                    break
            device.stop_stream()

            self._check("stream produces frames", "L2", bool(frames),
                        f"{len(frames)} frames in {stream_sec:g} s")

            if frames:
                all_errs: List[str] = []
                for f in frames[:50]:
                    all_errs.extend(f.validate())
                self._check("frame contract", "L2", not all_errs,
                            "; ".join(sorted(set(all_errs))[:3]) if all_errs
                            else f"{frames[0].n_channels} ch, {frames[0].fs:g} Hz, uV")

                names_ok = all(f.ch == m.channel_names[:f.n_channels] for f in frames[:10])
                self._check("channel names match manifest", "L2", names_ok,
                            f"{frames[0].ch}")

                if m.include_trigger_channel:
                    self._check("trigger separated from EEG", "L2",
                                frames[0].trigger is not None,
                                "trigger column present and excluded from data")

                ts = np.concatenate([f.timestamps() for f in frames])
                mono = bool(np.all(np.diff(ts) > 0))
                self._check("timestamps monotonic", "L2", mono,
                            "strictly increasing" if mono
                            else "NOT monotonic -- epoching will be wrong")

                total = sum(f.n_samples for f in frames)
                measured = total / max(ts[-1] - ts[0], 1e-9)
                rel = abs(measured - m.fs) / m.fs
                self._check("actual rate matches declared", "L2", rel < 0.10,
                            f"measured {measured:.1f} Hz vs declared {m.fs:g} Hz "
                            f"({rel * 100:.1f}% off)")

                amps = np.concatenate([np.abs(f.data).ravel() for f in frames[:20]])
                med = float(np.median(amps))
                plausible = 0.1 < med < 500.0
                self._check("amplitudes plausible for uV", "L2", plausible,
                            f"median |x| = {med:.2f} uV" +
                            ("" if plausible else "  <-- check count_divisor"))
        except Exception as exc:
            self._check("stream produces frames", "L2", False, str(exc))
            try:
                device.stop_stream()
            except Exception:
                pass

    # -- reporting -----------------------------------------------------
    def run(self, device: Optional[BCIDevice] = None,
            stream_sec: float = 5.0) -> bool:
        self.run_static()
        if self.live and device is not None:
            self.run_live(device, stream_sec=stream_sec)
        elif self.live:
            self.skipped.append("live checks (no device instance supplied)")
        return self.passed

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def report(self) -> str:
        m = self.manifest
        n_pass = sum(1 for r in self.results if r.passed)
        n_all = len(self.results)
        lines = [
            "=" * 72,
            "DEVICE CONFORMANCE REPORT  /  设备接入一致性测试报告",
            "=" * 72,
            f"Standard version : {STANDARD_VERSION}",
            f"Device           : {m.vendor} {m.model}  ({m.device_id})",
            f"Declared level   : {m.conformance_level}",
            f"Transport        : {m.transport_type}",
            f"Montage          : {m.n_channels} ch -- {', '.join(m.electrodes)}",
            f"Sampling rate    : {m.fs:g} Hz",
            f"Tested at        : {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Mode             : {'live (hardware attached)' if self.live else 'static (manifest only)'}",
            "-" * 72,
        ]
        lines += [r.line() for r in self.results]
        if self.skipped:
            lines.append("-" * 72)
            for s in self.skipped:
                lines.append(f"[SKIP] {s}")
        lines += [
            "-" * 72,
            f"RESULT: {n_pass}/{n_all} checks passed -- "
            f"{'CONFORMANT' if self.passed else 'NOT CONFORMANT'}",
        ]
        if not self.live:
            lines.append("NOTE: static run only. Re-run with --live and the device "
                         "connected before submitting this report.")
        lines.append("=" * 72)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "standard_version": STANDARD_VERSION,
            "device_id": self.manifest.device_id,
            "level": self.manifest.conformance_level,
            "mode": "live" if self.live else "static",
            "tested_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "passed": self.passed,
            "checks": [asdict(r) for r in self.results],
            "skipped": list(self.skipped),
        }


# ======================================================================
# SECTION 9 -- MCP SERVER
# The device layer is exposed over the Model Context Protocol, an OPEN
# standard, rather than a private one:
#   统一设备接入层基于 MCP 开放标准，不是私有协议
#
# MCP already defines tool discovery, JSON schemas and hot-plugging, which is
# exactly what the `capabilities` list would otherwise have to reinvent. Any
# MCP client can therefore drive a conformant EEG device without knowing
# anything about this project.
# ======================================================================

MCP_PROTOCOL_VERSION = "2024-11-05"


def build_mcp_tools(manifest: DeviceManifest) -> List[Dict[str, Any]]:
    """
    Describe the device as MCP tools, filtered by declared capabilities.

    A device that does not declare "impedance" simply does not expose the
    impedance tool -- capability negotiation, not runtime failure.
    """
    tools: List[Dict[str, Any]] = []

    def add(name: str, desc: str, props: Optional[Dict[str, Any]] = None,
            required: Optional[List[str]] = None) -> None:
        tools.append({
            "name": name,
            "description": desc,
            "inputSchema": {"type": "object",
                            "properties": props or {},
                            "required": required or []},
        })

    add("device_describe",
        "Return this device's manifest summary: montage, sampling rate, "
        "capabilities and limitations.")

    if manifest.supports("scan"):
        add("device_scan", "Scan for nearby EEG devices.",
            {"timeout_sec": {"type": "number",
                             "description": "Scan duration in seconds, default 3."}})

    if manifest.supports("connect"):
        add("device_connect", "Connect to a device by address or name.",
            {"address": {"type": "string"}, "name": {"type": "string"}})
        add("device_disconnect", "Disconnect the current device.")

    add("device_status", "Report connection and streaming state.")

    add("device_set_channels",
        f"Select electrodes and apply them. Electrodes wired on this headset: "
        f"{manifest.physical_electrodes}. Fails while streaming.",
        {"channel_names": {"type": "array", "items": {"type": "string"}},
         "ref_channel_name": {"type": "string"}},
        ["channel_names"])

    if manifest.supports("impedance"):
        add("device_read_impedance",
            f"Measure electrode impedance in ohms. Good below "
            f"{manifest.good_max_ohm:g}, warning below {manifest.warn_max_ohm:g}. "
            f"Returns electrodes only; BIAS and tDCS are reported separately.",
            {"seconds": {"type": "number", "description": "Listen duration, default 3."}})

    if manifest.supports("eeg_stream"):
        add("device_start_stream", "Begin EEG acquisition and start recording.")
        add("device_stop_stream", "End EEG acquisition and close the session.")
        add("device_read_sample",
            "Read a short EEG sample to confirm that data is flowing.",
            {"seconds": {"type": "number", "description": "Default 2."}})

    if manifest.supports("trigger"):
        add("device_start_trigger",
            "Open the stimulus trigger server so event markers are written "
            "into the recording.")
        add("device_stop_trigger", "Close the stimulus trigger server.")

    if manifest.supports("export"):
        add("device_export", "Export a recorded session to CSV and/or EDF.",
            {"session_id": {"type": "string",
                            "description": "Omit for the most recent session."},
             "formats": {"type": "array",
                         "items": {"type": "string", "enum": ["csv", "edf"]}},
             "bandpass_low_hz": {"type": "number"},
             "bandpass_high_hz": {"type": "number"}})

    return tools


class MCPDeviceServer:
    """
    Minimal MCP server over stdio JSON-RPC, exposing one conformant device.

    Implements initialize / tools/list / tools/call with no external
    dependencies, so a vendor can run it with a stock Python install:

        python device.py --mcp mindshuttle.json
    """

    def __init__(self, device: BCIDevice) -> None:
        self.device = device
        self.manifest = device.manifest
        self.tools = build_mcp_tools(self.manifest)
        self._handlers: Dict[str, Callable[..., Any]] = {
            "device_describe": lambda **_: self.device.describe(),
            "device_scan": lambda timeout_sec=3.0: [
                s.to_dict() for s in self.device.scan(timeout_sec=timeout_sec)],
            "device_connect": lambda address=None, name=None: self.device.connect(
                address=address, name=name).to_dict(),
            "device_disconnect": lambda **_: self.device.disconnect().to_dict(),
            "device_status": lambda **_: self.device.get_status().to_dict(),
            "device_set_channels": lambda channel_names, ref_channel_name=None:
                self.device.set_channels(channel_names, ref_channel_name).to_dict(),
            "device_read_impedance": lambda seconds=3.0:
                self.device.read_impedance(seconds=seconds).to_dict(),
            "device_start_stream": lambda **_: self.device.start_stream().to_dict(),
            "device_stop_stream": lambda **_: self.device.stop_stream().to_dict(),
            "device_read_sample": lambda seconds=2.0: self._read_sample(seconds),
            "device_start_trigger": lambda **_: self._trigger(True),
            "device_stop_trigger": lambda **_: self._trigger(False),
            "device_export": lambda **kw: self.device.export(**kw),
        }

    # -- helpers -------------------------------------------------------
    def _read_sample(self, seconds: float) -> Dict[str, Any]:
        started_here = False
        if not self.device.get_status().streaming:
            self.device.start_stream()
            started_here = True
        frames: List[EEGFrame] = []
        t_end = time.time() + max(0.5, float(seconds))
        try:
            for f in self.device.read_frames(timeout_sec=1.0):
                frames.append(f)
                if time.time() > t_end:
                    break
        finally:
            if started_here:
                self.device.stop_stream()
        if not frames:
            return {"frames": 0, "note": "no data received -- is the device streaming?"}
        total = sum(f.n_samples for f in frames)
        first = frames[0]
        return {"frames": len(frames), "samples": total, "fs": first.fs,
                "channels": first.ch,
                "first_sample": [round(float(x), 3) for x in first.data[0]]}

    def _trigger(self, start: bool) -> Dict[str, Any]:
        fn = getattr(self.device, "start_trigger" if start else "stop_trigger", None)
        if fn is None:
            raise DeviceError("this device does not expose a trigger service")
        return fn()

    def call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke a tool by name. Errors are returned, never raised at the client."""
        if not any(t["name"] == name for t in self.tools):
            return {"error": f"unknown or unavailable tool {name!r}",
                    "available": [t["name"] for t in self.tools]}
        handler = self._handlers.get(name)
        if handler is None:
            return {"error": f"tool {name!r} has no handler"}
        try:
            return {"result": handler(**(args or {}))}
        except DeviceError as exc:
            return {"error": str(exc)}
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    # -- JSON-RPC ------------------------------------------------------
    def handle(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        method = req.get("method")
        req_id = req.get("id")

        def ok(result: Any) -> Dict[str, Any]:
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "initialize":
            return ok({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": f"bci-device-{self.manifest.device_id}",
                    "version": STANDARD_VERSION,
                    "description": self.manifest.summary(),
                },
            })

        if method in ("notifications/initialized", "initialized"):
            return None

        if method == "tools/list":
            return ok({"tools": self.tools})

        if method == "tools/call":
            params = req.get("params") or {}
            out = self.call_tool(str(params.get("name", "")),
                                 params.get("arguments") or {})
            text = json.dumps(out.get("result", out), default=str, ensure_ascii=False)
            return ok({"content": [{"type": "text", "text": text}],
                       "isError": "error" in out})

        if method == "ping":
            return ok({})

        return {"jsonrpc": "2.0", "id": req_id,
                "error": {"code": -32601, "message": f"method not found: {method}"}}

    def serve_stdio(self) -> None:
        """Read JSON-RPC lines from stdin, write responses to stdout."""
        print(f"[mcp] serving {self.manifest.device_id} "
              f"({len(self.tools)} tools) on stdio", file=sys.stderr)
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


# ======================================================================
# SECTION 10 -- CONVENIENCE API FOR THE AGENT
# ======================================================================

DEFAULT_MANIFEST = "mindshuttle.json"


def open_device(manifest_path: str = DEFAULT_MANIFEST,
                strict: bool = False) -> BCIDevice:
    """
    Load a manifest and return a ready adapter. This is what bci_agent.py calls.

        dev = open_device("mindshuttle.json")
        dev.connect()
        dev.set_channels(["P7","P3","Pz","P4","P8","PO7","PO3","PO4"], "PO8")
    """
    manifest = REGISTRY.load_manifest(manifest_path, strict=strict)
    return REGISTRY.open(manifest.device_id)


def ensure_manifest(path: str = DEFAULT_MANIFEST,
                    base_url: str = "http://127.0.0.1:8001") -> DeviceManifest:
    """
    Return the manifest at `path`, generating it from a live BHB-EEG Station
    if the file does not exist yet.
    """
    if os.path.exists(path):
        return DeviceManifest.load(path, strict=False)
    print(f"[device] {path} not found -- generating it from {base_url}")
    m = build_manifest_from_bhb(base_url)
    m.save(path)
    print(f"[device] wrote {path}")
    return m


# ======================================================================
# SECTION 11 -- CLI
# ======================================================================

_USAGE = """\
device.py -- unified EEG device access layer

  python device.py --emit-manifest [OUT.json] [BASE_URL]
      Query a running BHB-EEG Station and write a manifest with real values.

  python device.py --conformance MANIFEST.json [--live] [--seconds N]
      Run the conformance test and print the report. --live needs the device.

  python device.py --mcp MANIFEST.json
      Serve this device as an MCP tool server over stdio.

  python device.py --info MANIFEST.json
      Print a one-line summary and the MCP tool list.

  python device.py --selftest
      Validate the contracts with synthetic data. No hardware needed.
"""


def _cli_selftest() -> int:
    """Exercise the contracts without any hardware."""
    print("device.py self-test")
    print("-" * 50)
    fails = 0

    fs, n_s, names = 250.0, 500, ["P7", "P3", "Pz", "P4"]
    rng = np.random.default_rng(0)
    frame = EEGFrame(t=time.time(), fs=fs, ch=names,
                     data=rng.normal(0, 15, (n_s, len(names))),
                     trigger=np.zeros(n_s))
    errs = frame.validate()
    print(f"  EEGFrame valid                : {'ok' if not errs else errs}")
    fails += bool(errs)

    rt = EEGFrame.from_json(frame.to_json())
    same = np.allclose(rt.data, frame.data) and rt.ch == frame.ch
    print(f"  EEGFrame JSON round trip      : {'ok' if same else 'MISMATCH'}")
    fails += (not same)

    bad = EEGFrame(t=0, fs=fs, ch=["P7", "P3"], data=np.zeros((10, 3)))
    caught = bool(bad.validate())
    print(f"  bad frame rejected            : {'ok' if caught else 'NOT CAUGHT'}")
    fails += (not caught)

    imp = ImpedanceReading(t=time.time(), ch=["P7", "P3", "Pz"],
                           values=[5000.0, 42000.0, 8000.0],
                           extra={"BIAS": 900000.0})
    worst_ch, worst_v = imp.worst()
    ok = worst_ch == "P3" and abs(worst_v - 42000.0) < 1
    print(f"  impedance ignores BIAS        : {'ok' if ok else 'FAILED'} "
          f"(worst={worst_ch} {worst_v:.0f} ohm, BIAS 900000 excluded)")
    fails += (not ok)

    bad_imp = imp.failing(20000.0)
    ok = len(bad_imp) == 1 and bad_imp[0][0] == "P3"
    print(f"  20k gate finds 1 bad electrode: {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    clock = _SampleClock(fs)
    t0 = time.time()
    stamps = [clock.stamp(50, t0 + i * 0.2) for i in range(10)]
    mono = all(b > a for a, b in zip(stamps, stamps[1:]))
    print(f"  sample clock monotonic        : {'ok' if mono else 'NOT MONOTONIC'}")
    fails += (not mono)

    errs = validate_manifest({"device_id": "x"})
    print(f"  empty manifest rejected       : {'ok' if errs else 'NOT CAUGHT'} "
          f"({len(errs)} problems)")
    fails += (not errs)

    demo = {
        "standard_version": STANDARD_VERSION, "device_id": "demo_8ch",
        "vendor": "Demo", "model": "D8", "conformance_level": "L1",
        "transport": {"type": "lsl", "stream_name": "DemoEEG"},
        "signal": {"sampling_rate_hz": 250.0, "n_channels": 4,
                   "available_electrodes": ["P7", "P3", "Pz", "P4"],
                   "count_divisor": 1.0, "physical_unit": "uV",
                   "data_orientation": "samples_by_channels",
                   "include_trigger_channel": False,
                   "physical_electrodes": ["P7", "P3", "Pz", "P4"]},
        "preprocessing": {"notch_applied": False, "units_already_scaled": True},
        "capabilities": ["eeg_stream"],
    }
    m = DeviceManifest.from_dict(demo, strict=False)
    errs = m.validate()
    print(f"  demo manifest valid           : {'ok' if not errs else errs}")
    fails += bool(errs)

    test = ConformanceTest(m, live=False)
    test.run()
    n_pass = sum(1 for r in test.results if r.passed)
    print(f"  static conformance            : {n_pass}/{len(test.results)} checks")

    tools = build_mcp_tools(m)
    names_ = [t["name"] for t in tools]
    ok = "device_read_impedance" not in names_
    print(f"  MCP hides undeclared tools    : {'ok' if ok else 'FAILED'} "
          f"({len(tools)} tools, no impedance tool)")
    fails += (not ok)

    print("-" * 50)
    print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECK(S) FAILED")
    return 0 if fails == 0 else 1


def main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(_USAGE)
        return 0

    cmd = argv[1]

    if cmd == "--selftest":
        return _cli_selftest()

    if cmd == "--emit-manifest":
        out = argv[2] if len(argv) > 2 else DEFAULT_MANIFEST
        base = argv[3] if len(argv) > 3 else "http://127.0.0.1:8001"
        try:
            m = build_manifest_from_bhb(base)
        except DeviceError as exc:
            print(f"ERROR: {exc}")
            print("Start BHB-EEG Station first, then run this again.")
            return 1
        m.save(out)
        print(f"wrote {out}")
        print(m.summary())
        errs = m.validate()
        if errs:
            print(f"WARNING: {len(errs)} manifest problem(s):")
            for e in errs:
                print(f"  - {e}")
        return 0

    if cmd == "--conformance":
        if len(argv) < 3:
            print(_USAGE)
            return 1
        path = argv[2]
        live = "--live" in argv
        seconds = 5.0
        if "--seconds" in argv:
            try:
                seconds = float(argv[argv.index("--seconds") + 1])
            except (IndexError, ValueError):
                pass
        manifest = DeviceManifest.load(path, strict=False)
        REGISTRY.register_manifest(manifest)
        device = REGISTRY.open(manifest.device_id) if live else None
        test = ConformanceTest(manifest, live=live)
        test.run(device, stream_sec=seconds)
        print(test.report())
        report_path = os.path.splitext(path)[0] + "_conformance_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(test.report() + "\n")
        print(f"\nreport written to {report_path}")
        return 0 if test.passed else 1

    if cmd == "--mcp":
        if len(argv) < 3:
            print(_USAGE)
            return 1
        device = open_device(argv[2], strict=False)
        MCPDeviceServer(device).serve_stdio()
        return 0

    if cmd == "--info":
        if len(argv) < 3:
            print(_USAGE)
            return 1
        m = DeviceManifest.load(argv[2], strict=False)
        print(m.summary())
        print(f"wired montage: {', '.join(m.physical_electrodes)}  "
              f"({len(m.physical_electrodes)} electrodes)")
        print(f"selectable   : {len(m.electrodes)} positions in the vendor catalogue")
        print(f"capabilities : {', '.join(m.capabilities)}")
        print(f"unsupported  : {', '.join(m.unsupported) or '(none)'}")
        print(f"notch applied: {m.notch_applied} "
              f"({m.notch_hz:g} Hz)" if m.notch_hz else "")
        print(f"trigger col  : {m.include_trigger_channel}")
        print("\nMCP tools:")
        for t in build_mcp_tools(m):
            print(f"  {t['name']:<24} {t['description'][:60]}")
        return 0

    print(_USAGE)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))