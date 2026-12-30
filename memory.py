#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
memory.py  --  Knowledge base and memory for the MindShuttle BCI Agent.

Section 2 of the system architecture: 知识库与记忆模块.

FOUR KINDS OF MEMORY
--------------------
    Working    -- the live message list, owned by bci_agent.py (not here)
    Episodic   -- every session that ever ran            -> SQLite `sessions`
    Semantic   -- domain facts, fix guides, safety rules -> KnowledgeBase
    Procedural -- per-subject learned parameters         -> SQLite `profiles`

WHY THE SESSIONS TABLE MATTERS BEYOND THE SOFTWARE
--------------------------------------------------
The `sessions` table is deliberately shaped like the results table of the
thesis. Every row already contains subject, paradigm, montage, window length,
threshold, impedance outcome, accuracy, ITR and duration. When the experiment
is finished, `export_results_csv()` produces the table that goes into the paper
-- no separate bookkeeping, no transcription errors.

THE THREE HONESTY RULES  (non-negotiable)
-----------------------------------------
    1. Adaptation ranges are BOUNDED and published. See ADAPTATION_BOUNDS.
    2. Accuracy is measured against RECORDED GROUND TRUTH, never against what
       the classifier happened to choose. record_trial() requires an `intended`
       label; accuracy without it raises instead of guessing.
    3. Every adaptation is logged with old value, new value, reason and session.
       See the `adaptations` table and `explain_adaptations()`.

A hard rule follows from #1 and #2 and is enforced in code, not just in prose:
adaptation may never LOWER a confidence gate. Lowering the gate raises apparent
accuracy while lowering real accuracy; it is the exact dishonesty that was
removed from ssvep_speller.py earlier in this project. propose_adaptation()
refuses it and says why.

STORAGE
-------
    memory/bci_memory.db     SQLite: sessions, trials, profiles, adaptations
    memory/knowledge/*.md    Markdown knowledge documents
    words.txt                frequency-ordered word list for prediction

Optional: if `chromadb` and a sentence-transformers model are installed, the
knowledge base uses vector search. Otherwise it falls back to BM25-ish keyword
scoring implemented here. The fallback is not a stub -- it works, it is
deterministic, and it is what gets reported in the thesis for reproducibility.

Dependencies: standard library + numpy. chromadb is optional.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ======================================================================
# SECTION 1 -- PATHS AND CONSTANTS
# ======================================================================

def _project_dir() -> str:
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except Exception:
        return os.getcwd()


MEMORY_DIR = os.path.join(_project_dir(), "memory")
DB_PATH = os.path.join(MEMORY_DIR, "bci_memory.db")
KNOWLEDGE_DIR = os.path.join(MEMORY_DIR, "knowledge")
WORDS_PATH = os.path.join(_project_dir(), "words.txt")

SCHEMA_VERSION = 1


# ----------------------------------------------------------------------
# BOUNDED ADAPTATION
# Every tunable parameter, its legal range, and which direction is "safer".
# These bounds are published in the thesis. Nothing outside them is reachable.
# ----------------------------------------------------------------------

@dataclass(frozen=True)
class Bound:
    """One adaptable parameter."""
    name: str
    low: float
    high: float
    #: "up" means a larger value is the more conservative / stricter choice.
    stricter: str
    #: True for confidence gates, which adaptation may never loosen.
    is_gate: bool = False
    note: str = ""

    def clip(self, value: float) -> float:
        return float(np.clip(value, self.low, self.high))

    def in_range(self, value: float) -> bool:
        return self.low <= float(value) <= self.high

    def loosens(self, old: float, new: float) -> bool:
        """True if moving old -> new makes the parameter less strict."""
        return new < old if self.stricter == "up" else new > old


ADAPTATION_BOUNDS: Dict[str, Bound] = {
    "WINDOW_SEC": Bound(
        "WINDOW_SEC", 2.0, 5.0, stricter="up", is_gate=False,
        note="EEG window analysed per trial. Longer is more accurate but slower."),
    "FLICKER_SEC": Bound(
        "FLICKER_SEC", 2.0, 8.0, stricter="up", is_gate=False,
        note="Stimulus presentation time per SSVEP trial."),
    "CONFIDENCE_MARGIN": Bound(
        "CONFIDENCE_MARGIN", 0.25, 0.45, stricter="up", is_gate=True,
        note="Relative margin the winning target must beat the runner-up by."),
    "Z_MIN": Bound(
        "Z_MIN", 3.0, 6.0, stricter="up", is_gate=True,
        note="Standard deviations the winner must stand out from the field."),
}

#: Session count below which adaptation is not attempted at all.
MIN_SESSIONS_TO_ADAPT = 3

#: Trials below which a session is ignored for adaptation.
MIN_TRIALS_PER_SESSION = 10


# ======================================================================
# SECTION 2 -- RECORDS
# ======================================================================

@dataclass
class Trial:
    """
    One selection attempt.

    `intended` is the ground truth: the character the subject was INSTRUCTED to
    look at. Without it, accuracy is not computable and record_trial() refuses
    the row. This is honesty rule #2 made structural.
    """
    session_id: str
    index: int
    intended: str
    selected: Optional[str]
    committed: bool
    confidence: float = 0.0
    z_score: float = 0.0
    duration_sec: float = 0.0
    rejected_reason: str = ""
    t: float = field(default_factory=time.time)

    @property
    def correct(self) -> Optional[bool]:
        """None when nothing was committed -- a rejection is not a wrong answer."""
        if not self.committed or self.selected is None:
            return None
        return self.selected.upper() == self.intended.upper()


@dataclass
class Session:
    """
    One recording session. The column set doubles as the thesis results row.
    """
    session_id: str
    subject_id: str
    paradigm: str
    date: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    device_id: str = ""
    montage: str = ""
    fs: float = 0.0
    window_sec: float = 0.0
    confidence_margin: float = 0.0
    z_min: float = 0.0
    impedance_pass: Optional[bool] = None
    worst_impedance_ohm: Optional[float] = None
    bad_electrodes: str = ""
    n_trials: int = 0
    n_committed: int = 0
    n_correct: int = 0
    accuracy: Optional[float] = None
    itr_bits_per_min: Optional[float] = None
    duration_sec: float = 0.0
    n_targets: int = 0
    condition: str = ""            # e.g. "plain" or "predictive"
    workflow_name: str = ""
    errors: str = ""
    completed: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ======================================================================
# SECTION 3 -- METRICS
# ======================================================================

def itr_bits_per_selection(n_targets: int, accuracy: float) -> float:
    """
    Wolpaw information transfer rate, bits per selection.

    B = log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1))

    Reference: Wolpaw, Birbaumer, McFarland, Pfurtscheller & Vaughan (2002),
    "Brain-computer interfaces for communication and control",
    Clinical Neurophysiology 113(6):767-791.

    Edge cases are returned honestly:
      * accuracy at or below chance -> 0 bits (no information transferred)
      * accuracy of exactly 1.0     -> log2(N), the theoretical maximum
    """
    n = int(n_targets)
    p = float(accuracy)
    if n < 2:
        return 0.0
    chance = 1.0 / n
    if p <= chance:
        return 0.0
    if p >= 1.0:
        return math.log2(n)
    return (math.log2(n)
            + p * math.log2(p)
            + (1.0 - p) * math.log2((1.0 - p) / (n - 1)))


def itr_bits_per_minute(n_targets: int, accuracy: float,
                        seconds_per_selection: float) -> float:
    """Wolpaw ITR in bits/min. Returns 0.0 for non-positive timing."""
    if seconds_per_selection <= 0:
        return 0.0
    return itr_bits_per_selection(n_targets, accuracy) * (60.0 / seconds_per_selection)


def wilson_interval(n_correct: int, n_total: int,
                    z: float = 1.96) -> Tuple[float, float]:
    """
    Wilson score confidence interval for a proportion.

    Preferred over the normal approximation for the small n typical of BCI
    sessions, where accuracy is often near 1.0 and the naive interval runs
    past 100%.
    """
    if n_total <= 0:
        return (0.0, 0.0)
    p = n_correct / n_total
    d = 1 + z * z / n_total
    centre = (p + z * z / (2 * n_total)) / d
    half = (z / d) * math.sqrt(p * (1 - p) / n_total + z * z / (4 * n_total * n_total))
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise_trials(trials: Sequence[Trial], n_targets: int
                     ) -> Dict[str, Any]:
    """
    Compute honest session metrics from ground-truth trials.

    Reports TWO accuracies, because reporting only one is misleading:
      * accuracy_committed -- correct / committed. What the classifier achieves
        on the trials it accepted.
      * accuracy_all       -- correct / attempted. Counts rejections as failures.
        This is the number a user actually experiences.

    A confidence gate always flatters accuracy_committed, so both belong in the
    paper.
    """
    total = len(trials)
    committed = [t for t in trials if t.committed and t.selected is not None]
    correct = [t for t in committed if t.correct]
    n_com, n_cor = len(committed), len(correct)

    acc_com = (n_cor / n_com) if n_com else None
    acc_all = (n_cor / total) if total else None

    durations = [t.duration_sec for t in trials if t.duration_sec > 0]
    sec_per_sel = float(np.mean(durations)) if durations else 0.0

    out: Dict[str, Any] = {
        "n_trials": total,
        "n_committed": n_com,
        "n_correct": n_cor,
        "n_rejected": total - n_com,
        "rejection_rate": (total - n_com) / total if total else None,
        "accuracy_committed": acc_com,
        "accuracy_all": acc_all,
        "sec_per_selection": sec_per_sel,
        "n_targets": n_targets,
        "chance_level": 1.0 / n_targets if n_targets >= 2 else None,
    }
    if acc_com is not None and n_com:
        lo, hi = wilson_interval(n_cor, n_com)
        out["accuracy_ci95"] = (lo, hi)
        out["itr_bits_per_selection"] = itr_bits_per_selection(n_targets, acc_com)
        out["itr_bits_per_min"] = itr_bits_per_minute(n_targets, acc_com, sec_per_sel)
        # Effective ITR charges rejected trials their real time cost.
        if total:
            out["itr_bits_per_min_effective"] = itr_bits_per_minute(
                n_targets, acc_all if acc_all is not None else 0.0, sec_per_sel)
    return out


# ======================================================================
# SECTION 4 -- EPISODIC + PROCEDURAL STORE (SQLite)
# ======================================================================

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id          TEXT PRIMARY KEY,
    subject_id          TEXT NOT NULL,
    paradigm            TEXT NOT NULL,
    date                TEXT NOT NULL,
    device_id           TEXT,
    montage             TEXT,
    fs                  REAL,
    window_sec          REAL,
    confidence_margin   REAL,
    z_min               REAL,
    impedance_pass      INTEGER,
    worst_impedance_ohm REAL,
    bad_electrodes      TEXT,
    n_trials            INTEGER DEFAULT 0,
    n_committed         INTEGER DEFAULT 0,
    n_correct           INTEGER DEFAULT 0,
    accuracy            REAL,
    itr_bits_per_min    REAL,
    duration_sec        REAL,
    n_targets           INTEGER,
    condition           TEXT,
    workflow_name       TEXT,
    errors              TEXT,
    completed           INTEGER DEFAULT 0,
    notes               TEXT
);

CREATE TABLE IF NOT EXISTS trials (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    trial_index     INTEGER NOT NULL,
    t               REAL,
    intended        TEXT NOT NULL,
    selected        TEXT,
    committed       INTEGER NOT NULL,
    correct         INTEGER,
    confidence      REAL,
    z_score         REAL,
    duration_sec    REAL,
    rejected_reason TEXT,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id)
);

CREATE TABLE IF NOT EXISTS profiles (
    subject_id  TEXT NOT NULL,
    paradigm    TEXT NOT NULL,
    param       TEXT NOT NULL,
    value       REAL NOT NULL,
    updated_at  TEXT,
    PRIMARY KEY (subject_id, paradigm, param)
);

CREATE TABLE IF NOT EXISTS adaptations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    t           REAL,
    subject_id  TEXT NOT NULL,
    paradigm    TEXT NOT NULL,
    param       TEXT NOT NULL,
    old_value   REAL,
    new_value   REAL,
    reason      TEXT NOT NULL,
    session_id  TEXT,
    applied     INTEGER NOT NULL,
    refused_why TEXT
);

CREATE TABLE IF NOT EXISTS episodes (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    t           REAL NOT NULL,
    subject_id  TEXT,
    lang        TEXT,
    route       TEXT,
    workflow    TEXT,
    user_text   TEXT,
    tools       TEXT,
    ok          INTEGER NOT NULL,
    duration_s  REAL,
    answer      TEXT,
    learned     TEXT
);

CREATE INDEX IF NOT EXISTS idx_trials_session ON trials(session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_subject ON sessions(subject_id, paradigm);
CREATE INDEX IF NOT EXISTS idx_adapt_subject ON adaptations(subject_id, paradigm);
"""


class MemoryStore:
    """
    Episodic (sessions, trials) and procedural (profiles, adaptations) memory.

    Thread-safe: one connection guarded by a lock, which is enough for a desktop
    agent with a GUI thread plus a paradigm thread.
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
        self.path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),))
            self._conn.commit()

    # -- sessions ------------------------------------------------------
    def new_session_id(self, subject_id: str, paradigm: str) -> str:
        return f"{subject_id}_{paradigm}_{time.strftime('%Y%m%d_%H%M%S')}"

    def start_session(self, subject_id: str, paradigm: str, **kwargs: Any) -> Session:
        sid = kwargs.pop("session_id", None) or self.new_session_id(subject_id, paradigm)
        s = Session(session_id=sid, subject_id=subject_id, paradigm=paradigm, **kwargs)
        cols = list(s.to_dict())
        with self._lock:
            self._conn.execute(
                f"INSERT OR REPLACE INTO sessions ({','.join(cols)}) "
                f"VALUES ({','.join('?' * len(cols))})",
                [self._sql(v) for v in s.to_dict().values()])
            self._conn.commit()
        return s

    def update_session(self, session_id: str, **fields: Any) -> None:
        if not fields:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._conn.execute(f"UPDATE sessions SET {sets} WHERE session_id = ?",
                               [self._sql(v) for v in fields.values()] + [session_id])
            self._conn.commit()

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    def list_sessions(self, subject_id: Optional[str] = None,
                      paradigm: Optional[str] = None,
                      completed_only: bool = False,
                      limit: int = 200) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM sessions WHERE 1=1"
        args: List[Any] = []
        if subject_id:
            sql += " AND subject_id = ?"
            args.append(subject_id)
        if paradigm:
            sql += " AND paradigm = ?"
            args.append(paradigm)
        if completed_only:
            sql += " AND completed = 1"
        sql += " ORDER BY date DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    # -- trials --------------------------------------------------------
    def record_trial(self, trial: Trial) -> None:
        """
        Store one trial.

        Refuses a trial with no ground truth. A trial without `intended` cannot
        contribute to accuracy, and silently storing it would let an accuracy
        number be computed from the classifier's own choices -- which is exactly
        the failure mode this project removed.
        """
        if not str(trial.intended).strip():
            raise ValueError(
                "trial.intended (ground truth) is required. Accuracy must be "
                "measured against what the subject was told to look at, never "
                "against what the classifier chose.")
        c = trial.correct
        with self._lock:
            self._conn.execute(
                "INSERT INTO trials (session_id, trial_index, t, intended, selected,"
                " committed, correct, confidence, z_score, duration_sec, rejected_reason)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (trial.session_id, trial.index, trial.t, trial.intended,
                 trial.selected, int(trial.committed),
                 None if c is None else int(c),
                 trial.confidence, trial.z_score, trial.duration_sec,
                 trial.rejected_reason))
            self._conn.commit()

    def get_trials(self, session_id: str) -> List[Trial]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM trials WHERE session_id = ? ORDER BY trial_index",
                (session_id,)).fetchall()
        return [Trial(session_id=r["session_id"], index=r["trial_index"],
                      intended=r["intended"], selected=r["selected"],
                      committed=bool(r["committed"]), confidence=r["confidence"] or 0.0,
                      z_score=r["z_score"] or 0.0, duration_sec=r["duration_sec"] or 0.0,
                      rejected_reason=r["rejected_reason"] or "", t=r["t"] or 0.0)
                for r in rows]

    def finalize_session(self, session_id: str, n_targets: Optional[int] = None
                         ) -> Dict[str, Any]:
        """
        Compute metrics from stored trials and write them into the session row.

        This is the only place accuracy is ever written, and it is always
        derived from ground-truth trials.
        """
        sess = self.get_session(session_id)
        if sess is None:
            raise KeyError(f"unknown session {session_id!r}")
        n_t = int(n_targets or sess.get("n_targets") or 0)
        trials = self.get_trials(session_id)
        if not trials:
            self.update_session(session_id, completed=1,
                                notes="no trials recorded")
            return {"n_trials": 0, "note": "no trials recorded"}

        m = summarise_trials(trials, n_t)
        self.update_session(
            session_id,
            n_trials=m["n_trials"], n_committed=m["n_committed"],
            n_correct=m["n_correct"], accuracy=m.get("accuracy_committed"),
            itr_bits_per_min=m.get("itr_bits_per_min"),
            duration_sec=sum(t.duration_sec for t in trials),
            n_targets=n_t, completed=1)
        return m

    # -- profiles ------------------------------------------------------
    def get_profile(self, subject_id: str, paradigm: str) -> Dict[str, float]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT param, value FROM profiles WHERE subject_id = ? AND paradigm = ?",
                (subject_id, paradigm)).fetchall()
        return {r["param"]: float(r["value"]) for r in rows}

    def set_profile_param(self, subject_id: str, paradigm: str,
                          param: str, value: float) -> None:
        """Write a parameter, clipping to its published bound."""
        b = ADAPTATION_BOUNDS.get(param)
        v = b.clip(value) if b else float(value)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO profiles (subject_id, paradigm, param, value,"
                " updated_at) VALUES (?,?,?,?,?)",
                (subject_id, paradigm, param, v,
                 time.strftime("%Y-%m-%d %H:%M:%S")))
            self._conn.commit()

    def list_subjects(self) -> List[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT subject_id FROM sessions ORDER BY subject_id").fetchall()
        return [r["subject_id"] for r in rows]

    # -- adaptation log ------------------------------------------------
    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))
            self._conn.commit()

    # -- episodes: one row per agent turn (the Memory stage of the PAMLA loop) ----
    def log_episode(self, *, subject_id: Optional[str], lang: str, route: str,
                    workflow: str, user_text: str, tools: List[str], ok: bool,
                    duration_s: float, answer: str, learned: List[str]) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO episodes(t, subject_id, lang, route, workflow, user_text, tools,"
                " ok, duration_s, answer, learned) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), subject_id, lang, route, workflow, user_text[:500],
                 json.dumps(tools), int(ok), float(duration_s), answer[:500],
                 json.dumps(learned, ensure_ascii=False)))
            self._conn.commit()
            return int(cur.lastrowid)

    def list_episodes(self, limit: int = 50, subject_id: Optional[str] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM episodes", []
        if subject_id:
            q += " WHERE subject_id = ?"
            args.append(subject_id)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            return [dict(r) for r in self._conn.execute(q, args).fetchall()]

    def log_adaptation(self, subject_id: str, paradigm: str, param: str,
                       old_value: Optional[float], new_value: float,
                       reason: str, session_id: Optional[str] = None,
                       applied: bool = True, refused_why: str = "") -> None:
        """
        Record an adaptation -- including one that was REFUSED.

        Refusals are logged too. A silent refusal is indistinguishable from a
        bug, and the log is what makes the adaptation policy auditable in the
        thesis.
        """
        with self._lock:
            self._conn.execute(
                "INSERT INTO adaptations (t, subject_id, paradigm, param, old_value,"
                " new_value, reason, session_id, applied, refused_why)"
                " VALUES (?,?,?,?,?,?,?,?,?,?)",
                (time.time(), subject_id, paradigm, param, old_value, new_value,
                 reason, session_id, int(applied), refused_why))
            self._conn.commit()

    def get_adaptations(self, subject_id: Optional[str] = None,
                        limit: int = 200) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM adaptations"
        args: List[Any] = []
        if subject_id:
            sql += " WHERE subject_id = ?"
            args.append(subject_id)
        sql += " ORDER BY t DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    # -- export --------------------------------------------------------
    def export_results_csv(self, path: str,
                           paradigm: Optional[str] = None) -> str:
        """
        Write the sessions table as CSV. This is the thesis results table.
        """
        import csv
        rows = self.list_sessions(paradigm=paradigm, completed_only=True, limit=10000)
        if not rows:
            raise ValueError("no completed sessions to export")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return path

    def export_trials_csv(self, path: str, session_id: Optional[str] = None) -> str:
        """Write per-trial ground truth, for reviewers who ask for raw data."""
        import csv
        sql = "SELECT * FROM trials"
        args: List[Any] = []
        if session_id:
            sql += " WHERE session_id = ?"
            args.append(session_id)
        sql += " ORDER BY session_id, trial_index"
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql, args).fetchall()]
        if not rows:
            raise ValueError("no trials to export")
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return path

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _sql(v: Any) -> Any:
        if isinstance(v, bool):
            return int(v)
        return v

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ======================================================================
# SECTION 5 -- BOUNDED, AUDITED ADAPTATION
# ======================================================================

@dataclass
class AdaptationProposal:
    param: str
    old_value: float
    new_value: float
    reason: str
    applied: bool
    refused_why: str = ""

    def line(self) -> str:
        if not self.applied:
            return f"{self.param}: REFUSED {self.old_value:g} -> {self.new_value:g}  ({self.refused_why})"
        return f"{self.param}: {self.old_value:g} -> {self.new_value:g}  ({self.reason})"


class ParameterAdapter:
    """
    Per-subject parameter adaptation, bounded and fully audited.

    Policy, stated plainly so it can go in the thesis verbatim:

      * Adaptation begins only after MIN_SESSIONS_TO_ADAPT completed sessions.
      * Only parameters in ADAPTATION_BOUNDS may change, only within their
        published range.
      * A confidence gate is NEVER loosened. Gates may only be tightened.
      * Timing parameters move by at most one step per session.
      * Every change and every refusal is written to the adaptations table.
    """

    #: Largest fractional move allowed in one session, per parameter.
    MAX_STEP_FRAC = 0.20

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    # -- the safety check ---------------------------------------------
    def propose_adaptation(self, subject_id: str, paradigm: str, param: str,
                           old_value: float, new_value: float, reason: str,
                           session_id: Optional[str] = None
                           ) -> AdaptationProposal:
        """
        Evaluate one proposed change. Applies it, or refuses it with a reason.
        Either way it is logged.
        """
        b = ADAPTATION_BOUNDS.get(param)
        if b is None:
            p = AdaptationProposal(param, old_value, new_value, reason, False,
                                   f"{param} is not an adaptable parameter")
            self.store.log_adaptation(subject_id, paradigm, param, old_value,
                                      new_value, reason, session_id, False,
                                      p.refused_why)
            return p

        # HARD RULE: a confidence gate may never be loosened.
        if b.is_gate and b.loosens(old_value, new_value):
            why = ("refusing to loosen a confidence gate. Lowering the gate "
                   "raises apparent accuracy while lowering real accuracy.")
            p = AdaptationProposal(param, old_value, new_value, reason, False, why)
            self.store.log_adaptation(subject_id, paradigm, param, old_value,
                                      new_value, reason, session_id, False, why)
            return p

        clipped = b.clip(new_value)
        if clipped != new_value:
            reason += f" (clipped to published range [{b.low:g}, {b.high:g}])"

        span = abs(old_value) * self.MAX_STEP_FRAC or (b.high - b.low) * self.MAX_STEP_FRAC
        if abs(clipped - old_value) > span:
            clipped = old_value + math.copysign(span, clipped - old_value)
            clipped = b.clip(clipped)
            reason += f" (step limited to {self.MAX_STEP_FRAC:.0%} per session)"

        if abs(clipped - old_value) < 1e-9:
            why = "no change after bounds and step limiting"
            p = AdaptationProposal(param, old_value, old_value, reason, False, why)
            self.store.log_adaptation(subject_id, paradigm, param, old_value,
                                      old_value, reason, session_id, False, why)
            return p

        self.store.set_profile_param(subject_id, paradigm, param, clipped)
        self.store.log_adaptation(subject_id, paradigm, param, old_value,
                                  clipped, reason, session_id, True, "")
        return AdaptationProposal(param, old_value, clipped, reason, True)

    # -- the policy ----------------------------------------------------
    def review_subject(self, subject_id: str, paradigm: str,
                       defaults: Dict[str, float]) -> List[AdaptationProposal]:
        """
        Look at a subject's history and propose parameter changes.

        The rules are deliberately simple and readable, because a reviewer will
        ask what the adaptation actually does:

          low accuracy      -> lengthen the analysis window (more evidence)
          high rejection    -> lengthen the window; never lower the gate
          high accuracy AND
          low rejection     -> shorten the window (faster, keeps accuracy)
        """
        sessions = self.store.list_sessions(subject_id, paradigm,
                                            completed_only=True, limit=50)
        usable = [s for s in sessions if (s.get("n_trials") or 0) >= MIN_TRIALS_PER_SESSION]
        out: List[AdaptationProposal] = []

        if len(usable) < MIN_SESSIONS_TO_ADAPT:
            return out

        recent = usable[:5]
        accs = [s["accuracy"] for s in recent if s.get("accuracy") is not None]
        if not accs:
            return out
        mean_acc = float(np.mean(accs))

        rej = []
        for s in recent:
            n_t, n_c = s.get("n_trials") or 0, s.get("n_committed") or 0
            if n_t:
                rej.append((n_t - n_c) / n_t)
        mean_rej = float(np.mean(rej)) if rej else 0.0

        profile = self.store.get_profile(subject_id, paradigm)
        window = profile.get("WINDOW_SEC", defaults.get("WINDOW_SEC", 4.0))

        if mean_acc < 0.70:
            out.append(self.propose_adaptation(
                subject_id, paradigm, "WINDOW_SEC", window, window * 1.2,
                f"mean accuracy {mean_acc:.0%} over {len(recent)} sessions is "
                f"below 70%; lengthening the window gives the decoder more evidence"))
        elif mean_rej > 0.40:
            out.append(self.propose_adaptation(
                subject_id, paradigm, "WINDOW_SEC", window, window * 1.15,
                f"{mean_rej:.0%} of trials were rejected; lengthening the window "
                f"rather than lowering the confidence gate"))
        elif mean_acc > 0.90 and mean_rej < 0.15:
            out.append(self.propose_adaptation(
                subject_id, paradigm, "WINDOW_SEC", window, window * 0.9,
                f"accuracy {mean_acc:.0%} with only {mean_rej:.0%} rejected; "
                f"shortening the window to raise ITR"))

        return out

    def explain_adaptations(self, subject_id: str) -> str:
        """Human-readable audit trail, for the thesis appendix."""
        rows = self.store.get_adaptations(subject_id, limit=100)
        if not rows:
            return f"No adaptations recorded for {subject_id}."
        lines = [f"Adaptation history for {subject_id}", "-" * 60]
        for r in rows:
            stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["t"] or 0))
            if r["applied"]:
                lines.append(f"{stamp}  {r['param']}: {r['old_value']:g} -> "
                             f"{r['new_value']:g}")
                lines.append(f"            reason: {r['reason']}")
            else:
                lines.append(f"{stamp}  {r['param']}: REFUSED "
                             f"{r['old_value']:g} -> {r['new_value']:g}")
                lines.append(f"            refused: {r['refused_why']}")
            if r["session_id"]:
                lines.append(f"            session: {r['session_id']}")
        return "\n".join(lines)

    @staticmethod
    def bounds_table() -> str:
        """The published bounds, formatted for the thesis."""
        lines = [f"{'Parameter':<20}{'Range':<18}{'Gate':<7}Note", "-" * 78]
        for b in ADAPTATION_BOUNDS.values():
            rng = f"{b.low:g} - {b.high:g}"
            lines.append(f"{b.name:<20}{rng:<18}{'yes' if b.is_gate else 'no':<7}{b.note}")
        return "\n".join(lines)


# ======================================================================
# SECTION 6 -- SEMANTIC MEMORY / KNOWLEDGE BASE
# ======================================================================

_STOP = frozenset("""
a an and are as at be by for from has have how i in is it its of on or that the
to was were what when where which who why with you your do does did not no yes
""".split())


def _tokenize(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    category: str = "domain"
    source: str = ""

    def chunks(self, max_chars: int = 900) -> List[Tuple[str, str]]:
        """Split on markdown headings, then on size. Returns (chunk_id, text)."""
        parts = re.split(r"\n(?=#{1,6}\s)", self.text)
        out: List[Tuple[str, str]] = []
        for i, part in enumerate(parts):
            part = part.strip()
            if not part:
                continue
            if len(part) <= max_chars:
                out.append((f"{self.doc_id}#{i}", part))
                continue
            buf: List[str] = []
            size = 0
            n = 0
            for para in part.split("\n\n"):
                if size + len(para) > max_chars and buf:
                    out.append((f"{self.doc_id}#{i}.{n}", "\n\n".join(buf)))
                    buf, size, n = [], 0, n + 1
                buf.append(para)
                size += len(para)
            if buf:
                out.append((f"{self.doc_id}#{i}.{n}", "\n\n".join(buf)))
        return out


class KnowledgeBase:
    """
    Semantic memory over markdown documents.

    Retrieval uses BM25 over chunks. It is deterministic, needs no model
    download, and is reproducible from the thesis text alone -- which is why it
    is the layer that gets reported. If `chromadb` is installed, vector search
    is used as an additional signal and the two rankings are merged; the
    fallback path is never removed.

    Four knowledge categories, matching the lecture material:
        domain  -- what the paradigms are and how they work
        fix     -- what to do when something goes wrong
        safety  -- rules that must not be violated
        method  -- experiment procedure and reporting
    """

    def __init__(self, directory: str = KNOWLEDGE_DIR) -> None:
        self.directory = directory
        self.docs: Dict[str, Document] = {}
        self._chunks: List[Tuple[str, str, str]] = []   # (chunk_id, doc_id, text)
        self._tokens: List[List[str]] = []
        self._df: Dict[str, int] = {}
        self._avg_len = 1.0
        self._vector = None
        os.makedirs(directory, exist_ok=True)

    # -- loading -------------------------------------------------------
    def add_document(self, doc: Document) -> None:
        self.docs[doc.doc_id] = doc

    def load_directory(self, directory: Optional[str] = None) -> int:
        """Load every .md file. Category comes from a `category:` front line."""
        d = directory or self.directory
        if not os.path.isdir(d):
            return 0
        n = 0
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".md"):
                continue
            path = os.path.join(d, fn)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            except Exception as exc:
                print(f"[memory] could not read {fn}: {exc}")
                continue
            cat = "domain"
            m = re.match(r"^\s*category:\s*(\w+)\s*\n", text)
            if m:
                cat = m.group(1)
                text = text[m.end():]
            title = fn[:-3]
            m2 = re.search(r"^#\s+(.+)$", text, re.M)
            if m2:
                title = m2.group(1).strip()
            self.add_document(Document(doc_id=fn[:-3], title=title, text=text,
                                       category=cat, source=path))
            n += 1
        self.build_index()
        return n

    # -- indexing ------------------------------------------------------
    def build_index(self) -> None:
        self._chunks = []
        for doc in self.docs.values():
            for cid, text in doc.chunks():
                self._chunks.append((cid, doc.doc_id, text))
        self._tokens = [_tokenize(t) for _, _, t in self._chunks]
        self._df = {}
        for toks in self._tokens:
            for w in set(toks):
                self._df[w] = self._df.get(w, 0) + 1
        lens = [len(t) for t in self._tokens]
        self._avg_len = float(np.mean(lens)) if lens else 1.0
        self._try_build_vectors()

    def _try_build_vectors(self) -> None:
        """Build a Chroma collection if the optional dependency is present."""
        if not self._chunks:
            return
        try:
            import chromadb
        except Exception:
            self._vector = None
            return
        try:
            client = chromadb.EphemeralClient()
            col = client.get_or_create_collection("bci_knowledge")
            col.add(ids=[c[0] for c in self._chunks],
                    documents=[c[2] for c in self._chunks],
                    metadatas=[{"doc_id": c[1]} for c in self._chunks])
            self._vector = col
            print(f"[memory] vector index built over {len(self._chunks)} chunks")
        except Exception as exc:
            print(f"[memory] vector index unavailable ({exc}); using BM25 only")
            self._vector = None

    # -- retrieval -----------------------------------------------------
    def search(self, query: str, k: int = 3,
               category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Return the k best chunks with scores. Empty list when nothing matches --
        the agent must then say it does not know rather than inventing an answer.
        """
        if not self._chunks:
            return []
        q = _tokenize(query)
        if not q:
            return []

        n = len(self._chunks)
        k1, b = 1.5, 0.75
        scores = np.zeros(n)
        for i, toks in enumerate(self._tokens):
            if not toks:
                continue
            tf: Dict[str, int] = {}
            for w in toks:
                tf[w] = tf.get(w, 0) + 1
            dl = len(toks)
            s = 0.0
            for w in q:
                f = tf.get(w)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df.get(w, 0) + 0.5) /
                               (self._df.get(w, 0) + 0.5))
                s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self._avg_len))
            scores[i] = s

        if self._vector is not None:
            try:
                res = self._vector.query(query_texts=[query], n_results=min(k * 3, n))
                boost = {cid: 1.0 / (1 + rank)
                         for rank, cid in enumerate(res["ids"][0])}
                for i, (cid, _, _) in enumerate(self._chunks):
                    if cid in boost:
                        scores[i] += boost[cid] * max(scores.max(), 1.0) * 0.5
            except Exception:
                pass

        order = np.argsort(scores)[::-1]
        out: List[Dict[str, Any]] = []
        for i in order:
            if scores[i] <= 0:
                break
            cid, doc_id, text = self._chunks[i]
            doc = self.docs.get(doc_id)
            if category and doc and doc.category != category:
                continue
            out.append({"chunk_id": cid, "doc_id": doc_id,
                        "title": doc.title if doc else doc_id,
                        "category": doc.category if doc else "",
                        "score": float(scores[i]), "text": text})
            if len(out) >= k:
                break
        return out

    def answer_context(self, query: str, k: int = 3,
                       max_chars: int = 2400) -> str:
        """Format retrieved chunks for injection into an LLM prompt."""
        hits = self.search(query, k=k)
        if not hits:
            return ""
        parts: List[str] = []
        used = 0
        for h in hits:
            block = f"[{h['title']}]\n{h['text']}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n\n---\n\n".join(parts)

    def categories(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for d in self.docs.values():
            out[d.category] = out.get(d.category, 0) + 1
        return out


# ======================================================================
# SECTION 7 -- WORD PREDICTOR
# Layer 1 of predictive spelling: a local trie over a frequency-ordered list.
# This is the layer reported in the thesis, because it is fully reproducible.
# ======================================================================

class WordPredictor:
    """
    Prefix -> ranked completions, backed by a trie.

    Deterministic and offline. An optional LLM rerank can sit on top in the
    agent, but it must never block the flicker loop and must never change what
    is reported: the thesis numbers come from this layer alone.

    Ranking is by corpus frequency (the order of words.txt). Ties break
    alphabetically so the layout is stable across subjects -- important when
    each subject only does one session.
    """

    def __init__(self, words: Optional[Sequence[str]] = None) -> None:
        self._root: Dict[str, Any] = {}
        self._rank: Dict[str, int] = {}
        self.n_words = 0
        if words:
            self.load_words(words)

    # -- building ------------------------------------------------------
    def load_words(self, words: Sequence[str]) -> int:
        self._root = {}
        self._rank = {}
        n = 0
        for i, w in enumerate(words):
            w = str(w).strip().upper()
            if not w or not w.isalpha():
                continue
            if w in self._rank:
                continue
            self._rank[w] = i
            node = self._root
            for ch in w:
                node = node.setdefault(ch, {})
            node.setdefault("$", []).append(w)
            n += 1
        self.n_words = n
        return n

    def load_file(self, path: str = WORDS_PATH) -> int:
        """Load words.txt: one word per line, most frequent first."""
        if not os.path.exists(path):
            print(f"[memory] {path} not found; word prediction disabled")
            return 0
        with open(path, "r", encoding="utf-8") as f:
            words = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        n = self.load_words(words)
        print(f"[memory] word predictor loaded {n} words from {os.path.basename(path)}")
        return n

    # -- lookup --------------------------------------------------------
    def complete(self, prefix: str, k: int = 14) -> List[str]:
        """
        Return up to k completions of `prefix`, most frequent first.

        The exact prefix is included when it is itself a word, so a subject who
        has spelled a complete short word can commit it without extra steps.
        """
        p = str(prefix).strip().upper()
        if not p or not self.n_words:
            return []
        node = self._root
        for ch in p:
            node = node.get(ch)
            if node is None:
                return []

        found: List[str] = []
        stack = [node]
        while stack and len(found) < 4000:
            cur = stack.pop()
            for key, child in cur.items():
                if key == "$":
                    found.extend(child)
                else:
                    stack.append(child)

        found.sort(key=lambda w: (self._rank.get(w, 1 << 30), w))
        return found[:k]

    def is_word(self, text: str) -> bool:
        return str(text).strip().upper() in self._rank

    def rank_of(self, word: str) -> Optional[int]:
        return self._rank.get(str(word).strip().upper())

    # -- evaluation ----------------------------------------------------
    def selections_for(self, target: str, slots: int = 14) -> Dict[str, Any]:
        """
        How many selections this word costs with prediction vs without.

        This is the core measurement of the predictive-spelling experiment:
        selections per character should drop below 1.0 while accuracy stays
        unchanged. Simulating it here means the expected benefit can be
        computed for a word list BEFORE any subject is recorded.

        Model: on the letter screen the subject spells letters one at a time;
        after each letter the word screen is shown. If the target appears among
        the top `slots` completions, one more selection commits it.
        """
        w = str(target).strip().upper()
        if not w:
            return {"word": target, "plain": 0, "predictive": 0, "saved": 0}
        plain = len(w) + 1                       # letters + SPACE
        best = plain
        for i in range(1, len(w) + 1):
            cands = self.complete(w[:i], k=slots)
            if w in cands:
                # i letters, then one selection on the word screen
                best = min(best, i + 1)
                break
        return {"word": w, "plain": plain, "predictive": best,
                "saved": plain - best,
                "selections_per_char": best / len(w)}

    def expected_saving(self, sentence: str, slots: int = 14) -> Dict[str, Any]:
        """Aggregate selections_for() over a sentence."""
        words = [w for w in re.findall(r"[A-Za-z]+", sentence)]
        if not words:
            return {"words": 0}
        rows = [self.selections_for(w, slots) for w in words]
        plain = sum(r["plain"] for r in rows)
        pred = sum(r["predictive"] for r in rows)
        chars = sum(len(r["word"]) for r in rows)
        return {
            "words": len(rows),
            "characters": chars,
            "selections_plain": plain,
            "selections_predictive": pred,
            "reduction": (plain - pred) / plain if plain else 0.0,
            "selections_per_char_plain": plain / chars if chars else 0.0,
            "selections_per_char_predictive": pred / chars if chars else 0.0,
            "per_word": rows,
        }


# ======================================================================
# SECTION 8 -- FACADE
# One object the agent holds.
# ======================================================================

class Memory:
    """
    Everything in one place, so bci_agent.py holds a single object.

        mem = Memory()
        s = mem.store.start_session("S01", "ssvep", n_targets=16)
        mem.store.record_trial(Trial(s.session_id, 0, "G", "G", True, 0.42, 5.1, 8.2))
        print(mem.store.finalize_session(s.session_id))
    """

    def __init__(self, db_path: str = DB_PATH,
                 knowledge_dir: str = KNOWLEDGE_DIR,
                 words_path: str = WORDS_PATH,
                 load: bool = True) -> None:
        self.store = MemoryStore(db_path)
        self.adapter = ParameterAdapter(self.store)
        self.knowledge = KnowledgeBase(knowledge_dir)
        self.words = WordPredictor()
        if load:
            n_docs = self.knowledge.load_directory()
            if n_docs == 0:
                seed_knowledge(knowledge_dir)
                n_docs = self.knowledge.load_directory()
            self.words.load_file(words_path)
            print(f"[memory] {n_docs} knowledge documents, "
                  f"{len(self.store.list_subjects())} subject(s) on record")

    # -- convenience used by workflows ---------------------------------
    def parameters_for(self, subject_id: str, paradigm: str,
                       defaults: Dict[str, float]) -> Dict[str, float]:
        """Defaults overlaid with this subject's learned values, all bounded."""
        out = dict(defaults)
        for k, v in self.store.get_profile(subject_id, paradigm).items():
            b = ADAPTATION_BOUNDS.get(k)
            out[k] = b.clip(v) if b else v
        return out

    def review(self, subject_id: str, paradigm: str,
               defaults: Dict[str, float]) -> List[AdaptationProposal]:
        return self.adapter.review_subject(subject_id, paradigm, defaults)

    def recall(self, query: str, k: int = 3) -> str:
        return self.knowledge.answer_context(query, k=k)

    def close(self) -> None:
        self.store.close()


# ======================================================================
# SECTION 9 -- SEED KNOWLEDGE
# Written here so a fresh checkout has a working knowledge base. Edit the
# markdown files afterwards; they are the source of truth, not this function.
# ======================================================================

_SEED_DOCS: Dict[str, str] = {
    "ssvep.md": """category: domain
# SSVEP paradigm

Steady-state visually evoked potentials appear when a subject looks at a target
flickering at a fixed frequency. The visual cortex produces activity at that
frequency and its harmonics, strongest over occipital and parieto-occipital
electrodes.

Decoding uses filter-bank canonical correlation analysis (FBCCA), which is
training free. No calibration session is required, which is why the SSVEP
workflow has no calibration step.

Requirements: PO7, PO3, PO4, PO8 or equivalent posterior electrodes.
Typical performance: high information transfer rate, dependent on stable gaze.
Limitation: gaze dependent. A subject who cannot fixate reliably will see lower
accuracy; say so honestly.

Flicker frequencies must be separated by at least 0.5 Hz for a four second
window to distinguish them. Frequencies closer than that cannot be told apart
and will corrupt any accuracy measurement.
""",
    "impedance.md": """category: fix
# Electrode impedance

High impedance means poor contact between electrode and scalp. It adds noise,
line interference and drift, and it is the single most common cause of a failed
session.

Read the threshold from the device manifest rather than assuming a number.
Devices declare their own good and warning limits.

If an electrode is too high:
1. Part the hair under the electrode so metal touches scalp, not hair.
2. Add conductive gel or re-wet the sponge.
3. Press and rotate the electrode gently for a few seconds.
4. Re-measure. If it stays high after three attempts, check the cable and the
   reference electrode; a bad reference makes every channel look bad at once.

Never start a recording that failed the impedance gate. Data collected over a
bad electrode cannot be repaired afterwards.
""",
    "honesty.md": """category: safety
# Reporting rules

These rules are not stylistic. Violating them invalidates the results.

1. Accuracy is computed against recorded ground truth: the character the subject
   was instructed to look at. Never against the classifier's own choice.
2. Report both accuracies. Accuracy over committed trials shows what the
   classifier does when it is confident; accuracy over all attempted trials
   shows what the user experiences. A confidence gate always flatters the first.
3. Rejections are reported, not hidden. State the rejection rate.
4. Adaptation may tighten a confidence gate. It may never loosen one. Lowering a
   gate raises apparent accuracy while lowering real accuracy.
5. Every adaptation is logged with old value, new value, reason and session.
6. Adaptation ranges are bounded and the bounds are published.
7. Chance level is stated alongside every accuracy figure.
""",
    "safety_stimulation.md": """category: safety
# Flickering stimuli

Flickering visual stimuli can provoke seizures in people with photosensitive
epilepsy. Frequencies near 15-25 Hz carry the highest risk.

Required before any subject sees the speller:
- Screen for personal or family history of epilepsy or photosensitivity.
- Exclude anyone who reports it. This exclusion criterion belongs in the ethics
  submission and in the paper's methods section.
- Tell the subject they may stop at any moment, for any reason, without giving
  a reason.
- Keep sessions short and offer breaks.

If a subject reports discomfort, dizziness, headache or visual disturbance, stop
immediately. Do not resume in the same session.
""",
    "experiment_method.md": """category: method
# Running a subject

Order of operations, every time:

1. Confirm ethics approval covers this protocol and this subject group.
2. Obtain written informed consent before the headset is fitted.
3. Fit the cap, then measure impedance and pass the gate.
4. Record the intended text before the session starts. Accuracy cannot be
   computed afterwards if ground truth was never written down.
5. Run the condition. For counterbalanced designs, alternate which condition
   comes first across subjects.
6. Stop, export, and confirm the files exist before the subject leaves.
7. Write session notes while the session is fresh: anything unusual, any
   interruption, any electrode that misbehaved.

A session with no recorded ground truth is not a failed session. It is not a
session at all, because nothing measurable came out of it.
""",
}


def seed_knowledge(directory: str = KNOWLEDGE_DIR) -> int:
    """Write the seed documents if the knowledge folder is empty."""
    os.makedirs(directory, exist_ok=True)
    n = 0
    for fn, text in _SEED_DOCS.items():
        path = os.path.join(directory, fn)
        if os.path.exists(path):
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        n += 1
    if n:
        print(f"[memory] seeded {n} knowledge document(s) in {directory}")
    return n


# ======================================================================
# SECTION 10 -- SELF-TEST
# ======================================================================

def _selftest() -> int:
    import tempfile
    print("memory.py self-test")
    print("-" * 58)
    fails = 0
    tmp = tempfile.mkdtemp(prefix="bcimem_")
    store = MemoryStore(os.path.join(tmp, "t.db"))

    # -- sessions and honest accuracy ---------------------------------
    s = store.start_session("S01", "ssvep", n_targets=16, window_sec=4.0,
                            montage="P7,P3,Pz,P4,P8,PO7,PO3,PO4", fs=500.0)
    intended = list("HELLOWORLD")
    for i, ch in enumerate(intended):
        committed = i != 3                      # one rejection
        selected = ch if i != 5 else "X"        # one genuine error
        store.record_trial(Trial(s.session_id, i, ch,
                                 selected if committed else None,
                                 committed, 0.4, 5.0, 8.2))
    m = store.finalize_session(s.session_id, n_targets=16)
    ok = (m["n_trials"] == 10 and m["n_committed"] == 9 and m["n_correct"] == 8)
    print(f"  ground-truth accounting      : {'ok' if ok else 'FAILED'} "
          f"({m['n_correct']}/{m['n_committed']} committed, "
          f"{m['n_rejected']} rejected)")
    fails += (not ok)

    two = (abs(m["accuracy_committed"] - 8 / 9) < 1e-9
           and abs(m["accuracy_all"] - 8 / 10) < 1e-9)
    print(f"  reports BOTH accuracies      : {'ok' if two else 'FAILED'} "
          f"(committed {m['accuracy_committed']:.1%}, all {m['accuracy_all']:.1%})")
    fails += (not two)

    try:
        store.record_trial(Trial(s.session_id, 99, "", "A", True))
        print("  refuses trial w/o truth      : NOT CAUGHT")
        fails += 1
    except ValueError:
        print("  refuses trial w/o truth      : ok")

    # -- ITR -----------------------------------------------------------
    b = itr_bits_per_selection(16, 1.0)
    ok = abs(b - 4.0) < 1e-9
    print(f"  ITR at 100% over 16 targets  : {'ok' if ok else 'FAILED'} ({b:.2f} bits)")
    fails += (not ok)
    ok = itr_bits_per_selection(16, 1 / 16) == 0.0
    print(f"  ITR at chance is zero        : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- adaptation ----------------------------------------------------
    ad = ParameterAdapter(store)
    p = ad.propose_adaptation("S01", "ssvep", "Z_MIN", 4.0, 3.0,
                              "fewer rejections would be nice")
    ok = (not p.applied) and "gate" in p.refused_why
    print(f"  refuses to loosen a gate     : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    p = ad.propose_adaptation("S01", "ssvep", "Z_MIN", 4.0, 4.5,
                              "noisy subject; tightening")
    ok = p.applied and abs(p.new_value - 4.5) < 1e-9
    print(f"  allows tightening a gate     : {'ok' if ok else 'FAILED'} "
          f"({p.old_value:g} -> {p.new_value:g})")
    fails += (not ok)

    p = ad.propose_adaptation("S01", "ssvep", "WINDOW_SEC", 4.0, 99.0,
                              "runaway proposal")
    ok = p.applied and p.new_value <= ADAPTATION_BOUNDS["WINDOW_SEC"].high
    print(f"  clips to published bounds    : {'ok' if ok else 'FAILED'} "
          f"(99.0 -> {p.new_value:g}, max {ADAPTATION_BOUNDS['WINDOW_SEC'].high:g})")
    fails += (not ok)

    log = store.get_adaptations("S01")
    ok = len(log) == 3 and any(r["applied"] == 0 for r in log)
    print(f"  logs refusals as well        : {'ok' if ok else 'FAILED'} "
          f"({len(log)} entries, refusals included)")
    fails += (not ok)

    # -- knowledge -----------------------------------------------------
    kdir = os.path.join(tmp, "knowledge")
    seed_knowledge(kdir)
    kb = KnowledgeBase(kdir)
    n_docs = kb.load_directory()
    hits = kb.search("electrode impedance too high what do I do", k=2)
    ok = bool(hits) and hits[0]["category"] == "fix"
    print(f"  knowledge retrieval          : {'ok' if ok else 'FAILED'} "
          f"({n_docs} docs, top hit '{hits[0]['title'] if hits else 'none'}')")
    fails += (not ok)

    ok = kb.search("quantum tunnelling in bananas", k=2) == []
    print(f"  returns nothing when unknown : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- word prediction ----------------------------------------------
    wp = WordPredictor(["THE", "TO", "AND", "GOOD", "GO", "GOING", "GOT",
                        "GIVE", "GET", "HELLO", "HELP", "WORLD", "WORK"])
    c = wp.complete("GO", k=5)
    ok = c and c[0] == "GOOD"
    print(f"  completions frequency-ranked : {'ok' if ok else 'FAILED'} ({c})")
    fails += (not ok)

    r = wp.selections_for("HELLO", slots=14)
    ok = r["predictive"] < r["plain"]
    print(f"  prediction saves selections  : {'ok' if ok else 'FAILED'} "
          f"(HELLO: {r['plain']} -> {r['predictive']})")
    fails += (not ok)

    e = wp.expected_saving("GO GET THE GOOD WORK")
    print(f"  sentence-level reduction     : {e['reduction']:.0%} "
          f"({e['selections_plain']} -> {e['selections_predictive']} selections)")

    # -- export --------------------------------------------------------
    try:
        out = store.export_results_csv(os.path.join(tmp, "results.csv"))
        ok = os.path.exists(out)
        print(f"  results CSV export           : {'ok' if ok else 'FAILED'}")
        fails += (not ok)
    except Exception as exc:
        print(f"  results CSV export           : FAILED ({exc})")
        fails += 1

    store.close()
    print("-" * 58)
    print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECK(S) FAILED")
    return 0 if fails == 0 else 1


_USAGE = """\
memory.py -- knowledge base and memory for the BCI Agent

  python memory.py --selftest
      Run all contract checks on a temporary database. No hardware needed.

  python memory.py --seed
      Write the seed knowledge documents into memory/knowledge/.

  python memory.py --bounds
      Print the published adaptation bounds table (for the thesis).

  python memory.py --sessions [SUBJECT]
      List recorded sessions.

  python memory.py --export results.csv
      Export completed sessions as the thesis results table.

  python memory.py --history SUBJECT
      Print the adaptation audit trail for one subject.

  python memory.py --ask "your question"
      Query the knowledge base.
"""


def main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(_USAGE)
        return 0
    cmd = argv[1]

    if cmd == "--selftest":
        return _selftest()

    if cmd == "--seed":
        n = seed_knowledge()
        print(f"{n} document(s) written to {KNOWLEDGE_DIR}")
        return 0

    if cmd == "--bounds":
        print("Published adaptation bounds")
        print()
        print(ParameterAdapter.bounds_table())
        print()
        print(f"Adaptation starts after {MIN_SESSIONS_TO_ADAPT} completed sessions "
              f"of at least {MIN_TRIALS_PER_SESSION} trials.")
        print("Confidence gates may be tightened, never loosened.")
        return 0

    if cmd == "--sessions":
        store = MemoryStore()
        subject = argv[2] if len(argv) > 2 else None
        rows = store.list_sessions(subject_id=subject)
        if not rows:
            print("no sessions recorded yet")
            return 0
        print(f"{'session_id':<34}{'subj':<7}{'para':<8}{'acc':>7}{'ITR':>9}  date")
        for r in rows:
            acc = f"{r['accuracy']:.1%}" if r["accuracy"] is not None else "-"
            itr = f"{r['itr_bits_per_min']:.1f}" if r["itr_bits_per_min"] is not None else "-"
            print(f"{r['session_id']:<34}{r['subject_id']:<7}{r['paradigm']:<8}"
                  f"{acc:>7}{itr:>9}  {r['date']}")
        store.close()
        return 0

    if cmd == "--export":
        out = argv[2] if len(argv) > 2 else "results.csv"
        store = MemoryStore()
        try:
            print(f"wrote {store.export_results_csv(out)}")
        except ValueError as exc:
            print(f"nothing to export: {exc}")
            return 1
        finally:
            store.close()
        return 0

    if cmd == "--history":
        if len(argv) < 3:
            print(_USAGE)
            return 1
        store = MemoryStore()
        print(ParameterAdapter(store).explain_adaptations(argv[2]))
        store.close()
        return 0

    if cmd == "--ask":
        if len(argv) < 3:
            print(_USAGE)
            return 1
        kb = KnowledgeBase()
        if kb.load_directory() == 0:
            seed_knowledge()
            kb.load_directory()
        hits = kb.search(" ".join(argv[2:]), k=3)
        if not hits:
            print("Nothing in the knowledge base matches that.")
            return 0
        for h in hits:
            print(f"\n--- {h['title']}  [{h['category']}]  score {h['score']:.2f} ---")
            print(h["text"][:700])
        return 0

    print(_USAGE)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv))