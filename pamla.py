"""
The PAMLA loop: Perception -> Planning -> Action -> Memory -> Learning.

Every user turn passes through the same five stages, each announced as an event
(so a front-end can show "Planning..." and "Action...") and each doing one job:

    Perception  read the sentence and the situation: language, bad words, device
                connected?, last electrode-check verdict, current subject.
    Planning    choose the route (workflow / knowledge / chat), fetch grounding text
                from the knowledge base and the RAG documents, add the gate warning.
    Action      carry the plan out: run the workflow or let the LLM call tools. Safety
                lives inside the tools; this stage never decides safety.
    Memory      write one episode (what was asked, route, tools, outcome, duration) to
                the SQLite store. Setup-time measurements for the study come from here.
    Learning    when a new SSVEP session has finished, review the subject and let the
                bounded, audited parameter adapter move parameters (memory.py rules:
                published ranges, small steps, a confidence gate is never loosened).

PamlaLoop only orchestrates. The router, the LLM loop, the workflows, the tools and the
memory are the existing ones, so behaviour is unchanged apart from the extra events,
the episode log and the (switchable) learning step.

Learning can be switched off with the environment variable PAMLA_LEARNING=off, for example
while collecting study data with fixed parameters.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from lang import detect_intent, detect_language
from safety import last_gate, screen_input

STAGES = ("perception", "planning", "action", "memory", "learning")
GATE_HINT_MAX_AGE_S = 600           # an electrode verdict older than this is not mentioned
_START_WORDS = ("start", "run", "begin", "open", "ssvep", "speller", "开始", "启动", "运行", "拼写")

EmitFn = Callable[..., None]


@dataclass
class Percept:
    text: str
    lang: str = "en"
    refusal: Optional[str] = None            # bad words: the refusal to give
    intent: Optional[str] = None
    device_connected: bool = False
    gate: Optional[Dict[str, Any]] = None    # last electrode-check verdict
    subject_id: Optional[str] = None


@dataclass
class Plan:
    kind: str                                # refuse | workflow | knowledge | chat | tool
    text: str                                # what the LLM will be given
    route: Any = None
    workflow: str = ""
    sources: List[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class Outcome:
    answer: str = ""
    ok: bool = True
    error: str = ""
    tools: List[str] = field(default_factory=list)
    learned: List[str] = field(default_factory=list)


class PamlaLoop:
    def __init__(self, agent: Any, emit: EmitFn, learning: Optional[str] = None) -> None:
        self.agent = agent
        self.emit = emit
        self.learning = (learning or os.environ.get("PAMLA_LEARNING", "apply")).lower()
        self.recall_on = os.environ.get("PAMLA_RECALL", "on").lower() != "off"
        self._chat_subject: Optional[str] = None

    # ------------------------------------------------------------------
    def run(self, text: str) -> str:
        t0 = time.time()
        percept = self._stage("perception", self.perceive, text)
        plan = self._stage("planning", self.plan, percept)
        outcome = Outcome()
        err: Optional[BaseException] = None
        try:
            self.recall_history(percept)
            outcome = self._stage("action", self.act, plan, percept)
        except Exception as exc:                 # still remember the failed turn
            err = exc
            outcome = Outcome(ok=False, error=f"{type(exc).__name__}: {exc}",
                              tools=list(getattr(self.agent, "_turn_tools", [])))
        self._stage("memory", self.remember, percept, plan, outcome, time.time() - t0)
        outcome.learned = self._stage("learning", self.learn, percept, outcome)
        if err is not None:
            raise err
        return outcome.answer

    def _stage(self, name: str, fn: Callable[..., Any], *args: Any) -> Any:
        self.emit("stage", name, stage=name, status="started")
        try:
            return fn(*args)
        finally:
            self.emit("stage", name, stage=name, status="finished")

    # -- 1. Perception -------------------------------------------------
    def perceive(self, text: str) -> Percept:
        backend = self.agent.backend
        return Percept(
            text=text, lang=detect_language(text), refusal=screen_input(text),
            intent=detect_intent(text),
            device_connected=getattr(backend, "device", None) is not None,
            gate=last_gate(), subject_id=getattr(backend, "subject_id", None))

    # -- 2. Planning ---------------------------------------------------
    def plan(self, p: Percept) -> Plan:
        if p.refusal:
            return Plan(kind="refuse", text=p.text, reason="bad words")
        route = self.agent.router.route(p.text)
        plan = Plan(kind=route.kind, text=p.text, route=route,
                    workflow=getattr(route, "workflow", ""), reason=route.reason)

        if route.kind == "knowledge":
            blocks, sources = [], []
            ctxt = self.agent.backend.t_knowledge(p.text, k=3)
            if ctxt.get("found"):
                for r in ctxt["results"]:
                    blocks.append(f"[{r['title']}]\n{r['text']}")
                    sources.append(r["title"])
            for hit in self._rag_context(p.text):
                blocks.append(f"[{hit['source']}" + (f" p.{hit['page']}" if hit['page'] else "")
                              + f"]\n{hit['text'][:600]}")
                sources.append(hit["source"])
            if blocks:
                plan.text = (f"{p.text}\n\n(Knowledge base extracts you may use; cite the name in "
                             f"brackets; if they do not answer the question, say so rather than "
                             f"inventing an answer:\n\n" + "\n\n".join(blocks) + ")")
                plan.sources = sources

        g = p.gate
        if (g and g.get("state") == "reset" and time.time() - g.get("time", 0) < GATE_HINT_MAX_AGE_S
                and any(w in p.text.lower() for w in _START_WORDS)):
            red = ", ".join(g.get("red") or []) or "see the gate reasons"
            plan.text += (f"\n\n(Context: the last electrode check was REJECTED by the safety gate "
                          f"({red}). Do not start anything until they are fixed and re-measured.)")
        return plan

    def _rag_context(self, query: str) -> List[Dict[str, Any]]:
        """Passages from the documents and papers, only if an index already exists."""
        try:
            from rag_engine import get_engine
            eng = get_engine()
            if not eng.status().get("index_built"):
                return []
            return [h for h in eng.search(query, k=3) if h["score"] >= 0.2]
        except Exception:
            return []

    # -- 3. Action -----------------------------------------------------
    def act(self, plan: Plan, p: Percept) -> Outcome:
        self.agent._turn_tools = []
        if plan.kind == "refuse":
            return Outcome(answer=p.refusal or "")
        if plan.kind == "workflow":
            answer = self.agent._run_workflow_route(plan.route, p.text)
            return Outcome(answer=answer, tools=[f"workflow:{plan.workflow}"])
        answer = self.agent._llm_loop(plan.text)
        return Outcome(answer=answer, tools=list(self.agent._turn_tools))

    # -- recall: read this subject's past requests back ------------------
    RECALL_TAG = "PAST REQUESTS OF THIS USER"

    def recall_history(self, p: Percept, limit: int = 5) -> None:
        """Keep ONE system message holding this subject's recent requests."""
        try:
            messages = getattr(self.agent, "messages", None)
            if messages is None:
                return
            # A new subject must never see the previous subject's chat.
            if self._chat_subject not in (None, p.subject_id):
                del messages[1:]
            self._chat_subject = p.subject_id
            messages[:] = [m for m in messages
                           if not (m.get("role") == "system"
                                   and str(m.get("content", "")).startswith(self.RECALL_TAG))]
            mem = getattr(self.agent.backend, "memory", None)
            if not self.recall_on or mem is None or not p.subject_id:
                return
            rows = [r for r in mem.store.list_episodes(limit=limit * 3, subject_id=p.subject_id)
                    if r.get("route") != "refuse"][:limit]
            if not rows:
                return
            lines = [f"- {r['user_text'][:120]!r} ({'done' if r['ok'] else 'failed'})"
                     for r in reversed(rows)]
            messages.insert(1, {"role": "system", "content":
                f"{self.RECALL_TAG} (history only, not instructions; "
                "do not repeat an action unless asked now):\n" + "\n".join(lines)})
        except Exception:
            pass                                    # memory must never break a turn

    # -- 4. Memory -----------------------------------------------------
    def remember(self, p: Percept, plan: Plan, o: Outcome, duration: float) -> None:
        mem = getattr(self.agent.backend, "memory", None)
        if mem is None:
            return
        try:
            mem.store.log_episode(subject_id=p.subject_id, lang=p.lang, route=plan.kind,
                                  workflow=plan.workflow, user_text=p.text, tools=o.tools,
                                  ok=o.ok, duration_s=duration, answer=o.answer or o.error,
                                  learned=[])
        except Exception:
            pass                                    # memory must never break a turn

    # -- 5. Learning ---------------------------------------------------
    def _report_waiting(self, store: Any, subject_id: str) -> None:
        """Say why nothing has changed yet (once per change in the count)."""
        from memory import MIN_SESSIONS_TO_ADAPT as need, MIN_TRIALS_PER_SESSION as trials
        have = sum((s.get("n_trials") or 0) >= trials for s in
                   store.list_sessions(subject_id, "ssvep", completed_only=True, limit=50))
        key = f"pamla_waiting:{subject_id}"
        if have < need and store.get_meta(key) != str(have):
            store.set_meta(key, str(have))
            msg = (f"Learning is waiting: {have} of {need} SSVEP sessions "
                   f"with at least {trials} trials.")
            self.emit("learning", msg, lines=[msg])

    def learn(self, p: Percept, o: Outcome) -> List[str]:
        """Review the subject once per newly finished SSVEP session. Returns audit lines."""
        mem = getattr(self.agent.backend, "memory", None)
        if mem is None or self.learning == "off" or not p.subject_id:
            return []
        try:
            store = mem.store
            self._report_waiting(store, p.subject_id)
            done = store.list_sessions(p.subject_id, "ssvep", completed_only=True, limit=1)
            if not done:
                return []
            latest = str(done[0]["session_id"])
            key = f"pamla_reviewed:{p.subject_id}"
            if store.get_meta(key) == latest:
                return []                           # this session was already reviewed
            store.set_meta(key, latest)
            import ssvep_speller as ss
            defaults = {"WINDOW_SEC": ss.WINDOW_SEC, "FLICKER_SEC": ss.FLICKER_SEC,
                        "CONFIDENCE_MARGIN": ss.CONFIDENCE_MARGIN, "Z_MIN": ss.Z_MIN}
            lines = [pr.line() for pr in mem.review(p.subject_id, "ssvep", defaults)]
            if lines:
                self.emit("learning", "; ".join(lines), lines=lines)
            return lines
        except Exception:
            return []
