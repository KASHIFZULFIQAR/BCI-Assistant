#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
workflow.py  --  Workflow engine for the MindShuttle BCI Agent.

Section 4 of the system architecture: 工作流引擎.

WHY A WORKFLOW ENGINE AND NOT JUST THE LLM
------------------------------------------
An LLM can forget to check impedance. A YAML file cannot.

Every experimental session must run the same steps in the same order, with the
same safety gates, or the sessions are not comparable and the data is not
publishable. Putting that order in a declarative file rather than in prompt text
makes it auditable: the reviewer can read workflows.yaml and see exactly what
happened, and the file can be printed in the thesis appendix.

The engine is general. The YAML is specific. One YAML per task.

Evidence this is needed: `_cmd_start_prep()` in the original agent was already a
hardcoded workflow -- connect, read options, select channels, apply, record --
written in Python, untestable, and silently broken because it read the wrong
field names. This file replaces that pattern.

NODE TYPES
----------
    tool       call a device method or a registered agent tool
    llm        ask the language model to produce text
    knowledge  retrieve from the knowledge base
    condition  a GATE: evaluate an expression, then pass / retry / abort
    set        compute a value into the context without calling anything
    prompt     ask the human operator a question and wait

GATES
-----
A gate is the whole point. It evaluates a boolean expression against results
collected so far and decides:

    pass     continue to the next step
    retry    jump back to a named step, up to max_retries
    abort    stop the workflow and report why

Thresholds should come from the DEVICE MANIFEST, not from the YAML, so that a
different headset with different limits is handled without editing the workflow:

    expr: "impedance.worst_ohm < device.good_max_ohm"

CONTEXT
-------
Every step writes its result into a context dict keyed by step id. Later steps
reference earlier ones by name inside expressions and parameter templates:

    - id: imp
      type: tool
      tool: read_impedance
    - id: gate
      type: condition
      expr: "imp.worst_ohm < device.good_max_ohm"

EXPRESSION SAFETY
-----------------
Expressions are evaluated with a restricted builtin set and no imports, no
attribute access on dunder names, and no assignment. This is not a sandbox
strong enough for untrusted input, and the file says so: workflows.yaml is
authored by the experimenter, not downloaded.

Dependencies: PyYAML (pip install pyyaml). Everything else is standard library.
"""

from __future__ import annotations

import json
import os
import re
import time
import traceback
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

# ======================================================================
# SECTION 1 -- CONSTANTS AND RESULT TYPES
# ======================================================================

NODE_TYPES = ("tool", "llm", "knowledge", "condition", "set", "prompt")

#: Gate outcomes.
GATE_PASS, GATE_RETRY, GATE_ABORT = "pass", "retry", "abort"

#: Task states, matching the A2A five-stage model used in bci_agent.py.
STATE_SUBMITTED = "submitted"      # 已提交
STATE_WORKING = "working"          # 处理中
STATE_INPUT_REQUIRED = "input"     # 需输入
STATE_COMPLETED = "completed"      # 完成
STATE_FAILED = "failed"            # 失败


class WorkflowError(RuntimeError):
    """Raised when a workflow cannot be loaded or run."""


@dataclass
class StepResult:
    """Outcome of one executed step."""
    step_id: str
    node_type: str
    ok: bool
    value: Any = None
    message: str = ""
    duration_sec: float = 0.0
    attempt: int = 1
    t: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # values can hold arbitrary objects; keep the log JSON-safe
        d["value"] = _jsonable(self.value)
        return d


@dataclass
class RunResult:
    """Outcome of a whole workflow run."""
    workflow: str
    state: str
    started_at: float
    finished_at: float = 0.0
    steps: List[StepResult] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    aborted_at: str = ""
    abort_reason: str = ""

    @property
    def ok(self) -> bool:
        return self.state == STATE_COMPLETED

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.finished_at or time.time()) - self.started_at)

    def summary(self) -> str:
        n_ok = sum(1 for s in self.steps if s.ok)
        head = (f"{self.workflow}: {self.state} "
                f"({n_ok}/{len(self.steps)} steps, {self.duration_sec:.1f} s)")
        if self.state == STATE_FAILED:
            where = f" at '{self.aborted_at}'" if self.aborted_at else ""
            head += f"\n  stopped{where}: {self.abort_reason or self.error}"
        return head

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow": self.workflow, "state": self.state,
            "duration_sec": self.duration_sec,
            "aborted_at": self.aborted_at, "abort_reason": self.abort_reason,
            "error": self.error,
            "steps": [s.to_dict() for s in self.steps],
            "context": _jsonable(self.context),
        }


def _jsonable(obj: Any) -> Any:
    """Best-effort conversion so results can be logged as JSON."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    for attr in ("to_dict", "_asdict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return _jsonable(fn())
            except Exception:
                pass
    return str(obj)


# ======================================================================
# SECTION 2 -- SAFE EXPRESSION EVALUATION
# ======================================================================

_SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "float": float,
    "int": int, "len": len, "max": max, "min": min, "round": round,
    "sorted": sorted, "sum": sum, "str": str, "list": list, "dict": dict,
}

_FORBIDDEN = re.compile(r"__|\bimport\b|\bexec\b|\beval\b|\bopen\b|\bcompile\b")


class _Dotted(dict):
    """
    Dict that also supports attribute access, so expressions can read
    `imp.worst_ohm` instead of `imp['worst_ohm']`. Nested dicts are wrapped
    lazily. Missing keys raise a clear error naming the step.
    """

    def __getattr__(self, name: str) -> Any:
        if name in self:
            v = self[name]
            return _Dotted(v) if isinstance(v, dict) else v
        raise WorkflowError(
            f"expression referenced '{name}', which is not available. "
            f"Available here: {sorted(self.keys())}")


def evaluate_expression(expr: str, context: Dict[str, Any]) -> Any:
    """
    Evaluate a gate expression against the run context.

    Restricted: no dunder names, no import/exec/eval/open, and only the safe
    builtins above. workflows.yaml is written by the experimenter, so this is
    a guard against mistakes, not a sandbox against attackers -- stated plainly
    rather than overclaimed.
    """
    if _FORBIDDEN.search(expr):
        raise WorkflowError(f"expression contains a forbidden construct: {expr!r}")
    env = {k: (_Dotted(v) if isinstance(v, dict) else v) for k, v in context.items()}
    try:
        return eval(expr, {"__builtins__": _SAFE_BUILTINS}, env)  # noqa: S307
    except WorkflowError:
        raise
    except Exception as exc:
        raise WorkflowError(f"could not evaluate {expr!r}: {exc}") from exc


_TEMPLATE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")


def render_template(value: Any, context: Dict[str, Any]) -> Any:
    """
    Substitute {{ expression }} inside strings, recursively through
    lists and dicts. A string that is ONLY a template keeps the original
    type, so `n: "{{ cfg.n_channels }}"` yields an int, not "8".
    """
    if isinstance(value, str):
        whole = _TEMPLATE.fullmatch(value.strip())
        if whole:
            return evaluate_expression(whole.group(1), context)
        return _TEMPLATE.sub(
            lambda m: str(evaluate_expression(m.group(1), context)), value)
    if isinstance(value, list):
        return [render_template(v, context) for v in value]
    if isinstance(value, dict):
        return {k: render_template(v, context) for k, v in value.items()}
    return value


# ======================================================================
# SECTION 3 -- WORKFLOW DEFINITION
# ======================================================================

@dataclass
class Step:
    """One node in a workflow."""
    id: str
    type: str
    # tool
    tool: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    # llm / knowledge
    prompt: str = ""
    query: str = ""
    k: int = 3
    # condition
    expr: str = ""
    on_fail: Dict[str, Any] = field(default_factory=dict)
    # set
    value: Any = None
    # presentation and control
    say: str = ""
    optional: bool = False
    timeout_sec: float = 0.0
    options: List[str] = field(default_factory=list)

    def validate(self) -> List[str]:
        errs: List[str] = []
        if not self.id:
            errs.append("step is missing an id")
        if self.type not in NODE_TYPES:
            errs.append(f"{self.id}: unknown node type {self.type!r}; "
                        f"valid: {list(NODE_TYPES)}")
        if self.type == "tool" and not self.tool:
            errs.append(f"{self.id}: tool step needs a 'tool' name")
        if self.type == "condition" and not self.expr:
            errs.append(f"{self.id}: condition step needs an 'expr'")
        if self.type == "llm" and not self.prompt:
            errs.append(f"{self.id}: llm step needs a 'prompt'")
        if self.type == "knowledge" and not self.query:
            errs.append(f"{self.id}: knowledge step needs a 'query'")
        if self.type == "prompt" and not self.say:
            errs.append(f"{self.id}: prompt step needs a 'say'")
        if self.type == "condition":
            action = self.on_fail.get("else", GATE_ABORT)
            if action not in (GATE_ABORT, GATE_PASS):
                errs.append(f"{self.id}: on_fail.else must be "
                            f"'{GATE_ABORT}' or '{GATE_PASS}', got {action!r}")
        return errs


@dataclass
class Workflow:
    name: str
    description: str = ""
    steps: List[Step] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        errs: List[str] = []
        if not self.steps:
            errs.append(f"{self.name}: workflow has no steps")
        seen = set()
        for s in self.steps:
            errs.extend(s.validate())
            if s.id in seen:
                errs.append(f"{self.name}: duplicate step id {s.id!r}")
            seen.add(s.id)
        ids = {s.id for s in self.steps}
        for s in self.steps:
            if s.type == "condition":
                tgt = s.on_fail.get("retry")
                if tgt and tgt not in ids:
                    errs.append(f"{s.id}: on_fail.retry points at unknown step {tgt!r}")
        return errs

    def step_index(self, step_id: str) -> int:
        for i, s in enumerate(self.steps):
            if s.id == step_id:
                return i
        raise WorkflowError(f"{self.name}: no step named {step_id!r}")


def load_workflows(path: str) -> Dict[str, Workflow]:
    """
    Load workflows.yaml.

    Expected shape:

        workflows:
          ssvep_session:
            description: "..."
            params: {subject_id: "S01"}
            steps:
              - id: scan
                type: tool
                tool: scan_devices
    """
    try:
        import yaml
    except ImportError as exc:
        raise WorkflowError("PyYAML is required: pip install pyyaml") from exc

    if not os.path.exists(path):
        raise WorkflowError(f"workflow file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    block = raw.get("workflows", raw)
    if not isinstance(block, dict):
        raise WorkflowError(f"{path}: expected a mapping of workflow name -> definition")

    out: Dict[str, Workflow] = {}
    problems: List[str] = []
    for name, body in block.items():
        if not isinstance(body, dict):
            problems.append(f"{name}: definition must be a mapping")
            continue
        steps: List[Step] = []
        for i, sraw in enumerate(body.get("steps") or []):
            if not isinstance(sraw, dict):
                problems.append(f"{name}: step {i} must be a mapping")
                continue
            known = {f for f in Step.__dataclass_fields__}
            unknown = set(sraw) - known
            if unknown:
                problems.append(f"{name}.{sraw.get('id', i)}: unknown key(s) "
                                f"{sorted(unknown)}")
            steps.append(Step(**{k: v for k, v in sraw.items() if k in known}))
        wf = Workflow(name=str(name),
                      description=str(body.get("description", "")),
                      steps=steps,
                      params=dict(body.get("params") or {}))
        problems.extend(wf.validate())
        out[wf.name] = wf

    if problems:
        joined = "\n  - ".join(problems)
        raise WorkflowError(f"{path} has problems:\n  - {joined}")
    return out


# ======================================================================
# SECTION 4 -- GATE HANDLER
# ======================================================================

@dataclass
class GateDecision:
    action: str
    message: str
    retry_step: str = ""
    attempts_used: int = 0
    max_retries: int = 0


class GateHandler:
    """
    Decides what happens when a condition step evaluates false.

    Defaults are deliberately strict: an unspecified failure aborts. A gate that
    quietly continued would be worse than no gate, because the resulting data
    would look valid.
    """

    def __init__(self) -> None:
        self._attempts: Dict[str, int] = {}

    def reset(self) -> None:
        self._attempts.clear()

    def decide(self, step: Step, context: Dict[str, Any]) -> GateDecision:
        cfg = step.on_fail or {}
        retry_step = str(cfg.get("retry") or "")
        max_retries = int(cfg.get("max_retries", 0))
        else_action = str(cfg.get("else", GATE_ABORT))

        try:
            message = render_template(str(cfg.get("message", "")), context)
        except WorkflowError:
            message = str(cfg.get("message", ""))
        if not message:
            message = f"gate '{step.id}' failed: {step.expr}"

        used = self._attempts.get(step.id, 0)
        if retry_step and used < max_retries:
            self._attempts[step.id] = used + 1
            return GateDecision(GATE_RETRY, message, retry_step,
                                used + 1, max_retries)

        if retry_step and max_retries:
            message = (f"{message} (still failing after {max_retries} "
                       f"attempt{'s' if max_retries != 1 else ''})")
        return GateDecision(else_action, message, retry_step, used, max_retries)


# ======================================================================
# SECTION 5 -- ENGINE
# ======================================================================

#: Signature of the optional event callback used for live GUI status.
#: event(kind, payload) where kind is one of the AG-UI style names below.
EventFn = Callable[[str, Dict[str, Any]], None]

EV_RUN_START = "run_start"
EV_STEP_START = "step_start"
EV_STEP_END = "step_end"
EV_GATE = "gate_check"
EV_RETRY = "retry"
EV_INPUT = "input_required"
EV_RUN_END = "run_end"


class WorkflowEngine:
    """
    Executes workflows.

    Wiring:
        engine = WorkflowEngine(
            tools={"scan_devices": dev.scan, ...},
            knowledge=memory.knowledge,
            llm=lambda prompt: agent.ask(prompt),
            device_facts={"good_max_ohm": 5000.0},
            on_event=gui.handle_event,
            ask_user=gui.ask,
        )
        result = engine.run(workflows["ssvep_session"], {"subject_id": "S01"})

    Everything except `tools` is optional; a workflow that uses a facility the
    engine was not given fails with a message naming the facility, rather than
    silently skipping the step.
    """

    def __init__(self,
                 tools: Optional[Dict[str, Callable[..., Any]]] = None,
                 knowledge: Any = None,
                 llm: Optional[Callable[[str], str]] = None,
                 device_facts: Optional[Dict[str, Any]] = None,
                 on_event: Optional[EventFn] = None,
                 ask_user: Optional[Callable[[str, List[str]], str]] = None,
                 stop_flag: Optional[Callable[[], bool]] = None,
                 verbose: bool = True) -> None:
        self.tools = dict(tools or {})
        self.knowledge = knowledge
        self.llm = llm
        self.device_facts = dict(device_facts or {})
        self.on_event = on_event
        self.ask_user = ask_user
        self.stop_flag = stop_flag
        self.verbose = verbose
        self.gate = GateHandler()

    # -- registration --------------------------------------------------
    def register_tool(self, name: str, fn: Callable[..., Any]) -> None:
        self.tools[name] = fn

    def register_tools(self, mapping: Dict[str, Callable[..., Any]]) -> None:
        self.tools.update(mapping)

    def set_device_facts(self, facts: Dict[str, Any]) -> None:
        """
        Publish manifest values into the expression namespace as `device.*`.

        This is what lets a gate read `device.good_max_ohm` instead of a
        hardcoded 20000. Change the headset, change the manifest, and the same
        workflow enforces the new headset's own declared limit.
        """
        self.device_facts = dict(facts)

    # -- events --------------------------------------------------------
    def _emit(self, kind: str, **payload: Any) -> None:
        if self.verbose:
            self._print(kind, payload)
        if self.on_event is not None:
            try:
                self.on_event(kind, payload)
            except Exception:
                pass

    @staticmethod
    def _print(kind: str, p: Dict[str, Any]) -> None:
        if kind == EV_RUN_START:
            print(f"[workflow] ---- {p.get('workflow')} ----")
        elif kind == EV_STEP_START:
            print(f"[workflow] {p.get('step')} ({p.get('node_type')}) ...")
        elif kind == EV_STEP_END:
            mark = "ok" if p.get("ok") else "FAILED"
            msg = p.get("message") or ""
            print(f"[workflow]   -> {mark}{(': ' + msg) if msg else ''}")
        elif kind == EV_GATE:
            print(f"[workflow]   gate {p.get('step')}: "
                  f"{'PASS' if p.get('passed') else 'FAIL'} -- {p.get('expr')}")
        elif kind == EV_RETRY:
            print(f"[workflow]   retry {p.get('attempt')}/{p.get('max_retries')} "
                  f"-> jumping back to '{p.get('target')}'")
        elif kind == EV_RUN_END:
            print(f"[workflow] ---- {p.get('state')} ----")

    # -- execution -----------------------------------------------------
    def run(self, workflow: Workflow,
            params: Optional[Dict[str, Any]] = None) -> RunResult:
        """Execute a workflow from the first step. Never raises; returns a RunResult."""
        self.gate.reset()
        ctx: Dict[str, Any] = dict(workflow.params)
        ctx.update(params or {})
        ctx["device"] = dict(self.device_facts)

        result = RunResult(workflow=workflow.name, state=STATE_WORKING,
                           started_at=time.time(), context=ctx)
        self._emit(EV_RUN_START, workflow=workflow.name,
                   description=workflow.description, n_steps=len(workflow.steps))

        i = 0
        guard = 0
        max_iterations = max(200, len(workflow.steps) * 20)

        while i < len(workflow.steps):
            guard += 1
            if guard > max_iterations:
                result.state = STATE_FAILED
                result.error = ("workflow exceeded the iteration limit; a retry "
                                "loop is not converging")
                break

            if self.stop_flag is not None and self.stop_flag():
                result.state = STATE_FAILED
                result.error = "stopped by the user"
                result.aborted_at = workflow.steps[i].id
                break

            step = workflow.steps[i]
            self._emit(EV_STEP_START, step=step.id, node_type=step.type,
                       say=render_safe(step.say, ctx))

            t0 = time.time()
            try:
                sr = self._execute(step, ctx)
            except Exception as exc:
                sr = StepResult(step.id, step.type, False, None,
                                f"{type(exc).__name__}: {exc}")
                if self.verbose:
                    traceback.print_exc()
            sr.duration_sec = time.time() - t0
            result.steps.append(sr)
            ctx[step.id] = sr.value
            self._emit(EV_STEP_END, step=step.id, ok=sr.ok, message=sr.message)

            # -- gate -------------------------------------------------
            if step.type == "condition":
                passed = bool(sr.value)
                self._emit(EV_GATE, step=step.id, expr=step.expr, passed=passed)
                if not passed:
                    decision = self.gate.decide(step, ctx)
                    if decision.action == GATE_RETRY:
                        self._emit(EV_RETRY, target=decision.retry_step,
                                   attempt=decision.attempts_used,
                                   max_retries=decision.max_retries,
                                   message=decision.message)
                        if self.ask_user is not None:
                            self.ask_user(decision.message, ["OK"])
                        i = workflow.step_index(decision.retry_step)
                        continue
                    if decision.action == GATE_ABORT:
                        result.state = STATE_FAILED
                        result.aborted_at = step.id
                        result.abort_reason = decision.message
                        break
                    # explicit pass-through, recorded so it is visible in the log
                    sr.message = f"gate failed but on_fail.else=pass -- {decision.message}"

            # -- non-gate failure --------------------------------------
            elif not sr.ok and not step.optional:
                result.state = STATE_FAILED
                result.aborted_at = step.id
                result.abort_reason = sr.message
                break

            i += 1

        if result.state == STATE_WORKING:
            result.state = STATE_COMPLETED
        result.finished_at = time.time()
        result.context = ctx
        self._emit(EV_RUN_END, state=result.state, workflow=workflow.name,
                   duration_sec=result.duration_sec,
                   reason=result.abort_reason or result.error)
        return result

    # -- node dispatch -------------------------------------------------
    def _execute(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        if step.type == "tool":
            return self._run_tool(step, ctx)
        if step.type == "condition":
            return self._run_condition(step, ctx)
        if step.type == "knowledge":
            return self._run_knowledge(step, ctx)
        if step.type == "llm":
            return self._run_llm(step, ctx)
        if step.type == "set":
            return self._run_set(step, ctx)
        if step.type == "prompt":
            return self._run_prompt(step, ctx)
        return StepResult(step.id, step.type, False, None,
                          f"unknown node type {step.type!r}")

    def _run_tool(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        fn = self.tools.get(step.tool)
        if fn is None:
            return StepResult(step.id, "tool", False, None,
                              f"tool {step.tool!r} is not registered. "
                              f"Available: {sorted(self.tools)}")
        try:
            params = render_template(step.params, ctx)
        except WorkflowError as exc:
            return StepResult(step.id, "tool", False, None, str(exc))
        try:
            value = fn(**params) if isinstance(params, dict) else fn(params)
        except Exception as exc:
            return StepResult(step.id, "tool", False, None,
                              f"{type(exc).__name__}: {exc}")
        return StepResult(step.id, "tool", True, _to_context(value),
                          _short(value))

    def _run_condition(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        try:
            value = bool(evaluate_expression(step.expr, ctx))
        except WorkflowError as exc:
            # A gate that cannot be evaluated must NOT be treated as passing.
            return StepResult(step.id, "condition", False, False, str(exc))
        return StepResult(step.id, "condition", True, value,
                          "passed" if value else "failed")

    def _run_knowledge(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        if self.knowledge is None:
            return StepResult(step.id, "knowledge", False, None,
                              "no knowledge base was given to the engine")
        try:
            query = render_template(step.query, ctx)
            text = self.knowledge.answer_context(str(query), k=int(step.k or 3))
        except Exception as exc:
            return StepResult(step.id, "knowledge", False, None,
                              f"{type(exc).__name__}: {exc}")
        if not text:
            return StepResult(step.id, "knowledge", True, "",
                              "nothing in the knowledge base matched")
        return StepResult(step.id, "knowledge", True, text,
                          f"{len(text)} characters retrieved")

    def _run_llm(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        if self.llm is None:
            return StepResult(step.id, "llm", False, None,
                              "no language model was given to the engine")
        try:
            prompt = str(render_template(step.prompt, ctx))
            text = self.llm(prompt)
        except Exception as exc:
            return StepResult(step.id, "llm", False, None,
                              f"{type(exc).__name__}: {exc}")
        return StepResult(step.id, "llm", True, text, _short(text))

    def _run_set(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        try:
            value = render_template(step.value, ctx)
        except WorkflowError as exc:
            return StepResult(step.id, "set", False, None, str(exc))
        return StepResult(step.id, "set", True, value, _short(value))

    def _run_prompt(self, step: Step, ctx: Dict[str, Any]) -> StepResult:
        if self.ask_user is None:
            return StepResult(step.id, "prompt", False, None,
                              "workflow needs operator input but no ask_user "
                              "callback was given to the engine")
        try:
            say = str(render_template(step.say, ctx))
        except WorkflowError as exc:
            return StepResult(step.id, "prompt", False, None, str(exc))
        self._emit(EV_INPUT, step=step.id, say=say, options=list(step.options))
        try:
            answer = self.ask_user(say, list(step.options))
        except Exception as exc:
            return StepResult(step.id, "prompt", False, None,
                              f"{type(exc).__name__}: {exc}")
        return StepResult(step.id, "prompt", True, answer, str(answer))


def render_safe(text: str, ctx: Dict[str, Any]) -> str:
    """Render a template but never raise -- used for cosmetic status lines."""
    if not text:
        return ""
    try:
        return str(render_template(text, ctx))
    except Exception:
        return text


def _to_context(value: Any) -> Any:
    """Normalise a tool return value so expressions can index into it."""
    if value is None or isinstance(value, (bool, int, float, str, list, dict)):
        return value
    for attr in ("to_dict", "_asdict"):
        fn = getattr(attr and getattr(value, attr, None) and value, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                break
    return value


def _short(value: Any, n: int = 90) -> str:
    try:
        s = json.dumps(_jsonable(value), ensure_ascii=False, default=str)
    except Exception:
        s = str(value)
    return s if len(s) <= n else s[: n - 3] + "..."


# ======================================================================
# SECTION 6 -- HELPERS THE WORKFLOWS RELY ON
# ======================================================================

def impedance_facts(reading: Any, good_max_ohm: float) -> Dict[str, Any]:
    """
    Turn an ImpedanceReading into plain numbers a gate expression can use.

    Uses ELECTRODES ONLY. The device layer has already separated BIAS and tDCS,
    so `worst_ohm` cannot be contaminated by a non-electrode -- a gate reading
    the raw frame would compare against a BIAS value in the hundreds of
    kiloohms and fail every time.
    """
    from safety import check_safety_gate, log_gate
    ch = list(getattr(reading, "ch", []) or [])
    vals = [float(v) for v in (getattr(reading, "values", []) or [])]
    if not vals:
        return {"n": 0, "worst_ohm": float("inf"), "worst_channel": "",
                "all_pass": False, "gate_passed": False,
                "gate_reasons": "no impedance data", "bad": [], "bad_names": "",
                "extra": dict(getattr(reading, "extra", {}) or {})}
    i = max(range(len(vals)), key=lambda j: vals[j])
    bad = [(ch[j] if j < len(ch) else str(j), vals[j])
           for j in range(len(vals)) if vals[j] > good_max_ohm]
    bad.sort(key=lambda x: -x[1])
    _imp = dict(zip(ch, vals))
    gate = check_safety_gate(_imp)
    log_gate(_imp, gate, tag="workflow")
    return {
        "n": len(vals),
        "gate_passed": gate.passed,
        "gate_reasons": "; ".join(gate.reasons),
        "gate_message": gate.message("en"),
        "n_red": len(gate.red),
        "values": vals,
        "channels": ch,
        "worst_ohm": vals[i],
        "worst_channel": ch[i] if i < len(ch) else str(i),
        "all_pass": not bad,
        "bad": [{"channel": c, "ohm": v} for c, v in bad],
        "bad_names": ", ".join(c for c, _ in bad),
        "n_bad": len(bad),
        "extra": dict(getattr(reading, "extra", {}) or {}),
    }


def device_facts_from_manifest(manifest: Any) -> Dict[str, Any]:
    """
    Extract the values workflows are allowed to reference as `device.*`.

    Everything here comes from the manifest, so a workflow never contains a
    hardcoded threshold, electrode name, or sampling rate.
    """
    def g(name: str, default: Any = None) -> Any:
        v = getattr(manifest, name, None)
        return default if v is None else v

    return {
        "device_id": g("device_id", ""),
        "vendor": g("vendor", ""),
        "model": g("model", ""),
        "fs": float(g("fs", 0.0) or 0.0),
        "n_channels": int(g("n_channels", 0) or 0),
        "electrodes": list(g("physical_electrodes", []) or []),
        "channel_names": list(g("channel_names", []) or []),
        "good_max_ohm": float(g("good_max_ohm", 20000.0) or 20000.0),
        "warn_max_ohm": float(g("warn_max_ohm", 50000.0) or 50000.0),
        "notch_applied": bool(g("notch_applied", False)),
        "include_trigger_channel": bool(g("include_trigger_channel", False)),
        "capabilities": list(g("capabilities", []) or []),
    }


# ======================================================================
# SECTION 7 -- WORKFLOW RUNNER FACADE
# ======================================================================

DEFAULT_WORKFLOWS = "workflows.yaml"


class WorkflowRunner:
    """
    Loads workflows.yaml and runs named workflows. This is what bci_agent.py holds.

        runner = WorkflowRunner("workflows.yaml", engine)
        result = runner.run("ssvep_session", {"subject_id": "S01"})
    """

    def __init__(self, path: str = DEFAULT_WORKFLOWS,
                 engine: Optional[WorkflowEngine] = None) -> None:
        self.path = path
        self.engine = engine or WorkflowEngine()
        self.workflows: Dict[str, Workflow] = {}
        self.load_error: str = ""
        self.reload()

    def reload(self) -> int:
        try:
            self.workflows = load_workflows(self.path)
            self.load_error = ""
        except WorkflowError as exc:
            self.workflows = {}
            self.load_error = str(exc)
            print(f"[workflow] {exc}")
        return len(self.workflows)

    def list(self) -> List[Dict[str, str]]:
        return [{"name": w.name, "description": w.description,
                 "steps": str(len(w.steps))} for w in self.workflows.values()]

    def has(self, name: str) -> bool:
        return name in self.workflows

    def run(self, name: str, params: Optional[Dict[str, Any]] = None) -> RunResult:
        if name not in self.workflows:
            r = RunResult(workflow=name, state=STATE_FAILED, started_at=time.time())
            r.finished_at = time.time()
            r.error = (f"no workflow named {name!r}. "
                       f"Available: {sorted(self.workflows)}"
                       + (f". Load error: {self.load_error}" if self.load_error else ""))
            return r
        return self.engine.run(self.workflows[name], params)

    def describe(self, name: str) -> str:
        wf = self.workflows.get(name)
        if wf is None:
            return f"no workflow named {name!r}"
        lines = [f"{wf.name} -- {wf.description}", "-" * 60]
        for i, s in enumerate(wf.steps, 1):
            head = f"{i:2}. {s.id:<18} {s.type}"
            if s.type == "tool":
                head += f"  -> {s.tool}"
            elif s.type == "condition":
                head += f"  -> {s.expr}"
            lines.append(head)
            if s.type == "condition" and s.on_fail:
                cfg = s.on_fail
                act = (f"retry {cfg['retry']} x{cfg.get('max_retries', 0)}, "
                       f"else {cfg.get('else', GATE_ABORT)}"
                       if cfg.get("retry") else cfg.get("else", GATE_ABORT))
                lines.append(f"      on fail: {act}")
        return "\n".join(lines)


# ======================================================================
# SECTION 8 -- SELF-TEST
# ======================================================================

_TEST_YAML = """
workflows:
  demo_gate:
    description: "impedance gate with retry, then record"
    steps:
      - id: connect
        type: tool
        tool: connect
        say: "Connecting to {{ device.model }}..."

      - id: imp
        type: tool
        tool: read_impedance
        say: "Measuring impedance..."

      - id: imp_gate
        type: condition
        expr: "imp.worst_ohm < device.good_max_ohm"
        on_fail:
          retry: imp
          max_retries: 2
          else: abort
          message: "Electrode {{ imp.worst_channel }} is at {{ imp.worst_ohm }} ohm. Re-gel it and press OK."

      - id: record
        type: tool
        tool: start_stream

  demo_abort:
    description: "gate that aborts immediately"
    steps:
      - id: imp
        type: tool
        tool: read_impedance
      - id: gate
        type: condition
        expr: "imp.worst_ohm < 1"
        on_fail:
          else: abort
          message: "impedance far too high"
      - id: never
        type: tool
        tool: start_stream
"""


class _FakeReading:
    def __init__(self, values, ch, extra=None):
        self.values, self.ch = values, ch
        self.extra = extra or {}


def _selftest() -> int:
    import tempfile
    print("workflow.py self-test")
    print("-" * 58)
    fails = 0

    # -- expressions ---------------------------------------------------
    ctx = {"imp": {"worst_ohm": 4200.0, "worst_channel": "P3"},
           "device": {"good_max_ohm": 5000.0}}
    ok = evaluate_expression("imp.worst_ohm < device.good_max_ohm", ctx) is True
    print(f"  dotted expression            : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    try:
        evaluate_expression("__import__('os').system('echo hi')", ctx)
        print("  blocks dunder expressions    : NOT CAUGHT")
        fails += 1
    except WorkflowError:
        print("  blocks dunder expressions    : ok")

    try:
        evaluate_expression("nope.value > 1", ctx)
        print("  names missing references     : NOT CAUGHT")
        fails += 1
    except WorkflowError as exc:
        ok = "nope" in str(exc)
        print(f"  names missing references     : {'ok' if ok else 'FAILED'}")
        fails += (not ok)

    t = render_template({"n": "{{ device.good_max_ohm }}",
                         "msg": "limit is {{ device.good_max_ohm }} ohm"}, ctx)
    ok = t["n"] == 5000.0 and isinstance(t["n"], float) and "5000" in t["msg"]
    print(f"  templates keep types         : {'ok' if ok else 'FAILED'} ({t})")
    fails += (not ok)

    # -- impedance facts exclude BIAS ----------------------------------
    r = _FakeReading([3000.0, 42000.0, 2500.0], ["P7", "P3", "Pz"],
                     {"BIAS": 900000.0})
    f = impedance_facts(r, 5000.0)
    ok = f["worst_channel"] == "P3" and f["n_bad"] == 1 and not f["all_pass"]
    print(f"  gate ignores BIAS            : {'ok' if ok else 'FAILED'} "
          f"(worst {f['worst_channel']} {f['worst_ohm']:.0f} ohm, "
          f"BIAS 900000 excluded)")
    fails += (not ok)

    # -- engine with retry then success --------------------------------
    tmp = tempfile.mkdtemp(prefix="bciwf_")
    path = os.path.join(tmp, "workflows.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(_TEST_YAML)

    calls = {"imp": 0}

    def fake_impedance():
        calls["imp"] += 1
        # bad, bad, then good -- exercises the retry path
        vals = [3000.0, 42000.0, 2500.0] if calls["imp"] < 3 else \
               [3000.0, 3900.0, 2500.0]
        return impedance_facts(_FakeReading(vals, ["P7", "P3", "Pz"],
                                            {"BIAS": 900000.0}), 5000.0)

    prompts: List[str] = []
    engine = WorkflowEngine(
        tools={"connect": lambda: {"connected": True},
               "read_impedance": fake_impedance,
               "start_stream": lambda: {"session_id": "S01_ssvep_x"}},
        device_facts={"model": "MindShuttle", "good_max_ohm": 5000.0},
        ask_user=lambda msg, opts: (prompts.append(msg), "OK")[1],
        verbose=False)

    runner = WorkflowRunner(path, engine)
    ok = runner.has("demo_gate") and runner.has("demo_abort")
    print(f"  loads workflows.yaml         : {'ok' if ok else 'FAILED'} "
          f"({len(runner.workflows)} workflows)")
    fails += (not ok)

    res = runner.run("demo_gate")
    ok = res.ok and calls["imp"] == 3
    print(f"  retry loop then pass         : {'ok' if ok else 'FAILED'} "
          f"({calls['imp']} impedance reads, state={res.state})")
    fails += (not ok)

    ok = bool(prompts) and "P3" in prompts[0] and "42000" in prompts[0]
    print(f"  gate message names electrode : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    ok = any(s.step_id == "record" and s.ok for s in res.steps)
    print(f"  continues after gate passes  : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- abort path ----------------------------------------------------
    res2 = runner.run("demo_abort")
    ok = (res2.state == STATE_FAILED and res2.aborted_at == "gate"
          and not any(s.step_id == "never" for s in res2.steps))
    print(f"  abort stops the workflow     : {'ok' if ok else 'FAILED'} "
          f"(stopped at '{res2.aborted_at}', later steps not run)")
    fails += (not ok)

    # -- unevaluable gate must not pass --------------------------------
    bad_step = Step(id="g", type="condition", expr="missing.thing > 1")
    sr = engine._run_condition(bad_step, {})
    ok = sr.value is False
    print(f"  broken gate does NOT pass    : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- missing tool is reported --------------------------------------
    sr = engine._run_tool(Step(id="x", type="tool", tool="nope"), {})
    ok = (not sr.ok) and "not registered" in sr.message
    print(f"  unknown tool reported        : {'ok' if ok else 'FAILED'}")
    fails += (not ok)

    # -- validation catches a bad retry target -------------------------
    bad_yaml = os.path.join(tmp, "bad.yaml")
    with open(bad_yaml, "w", encoding="utf-8") as fh:
        fh.write("workflows:\n  x:\n    steps:\n"
                 "      - id: a\n        type: condition\n        expr: 'True'\n"
                 "        on_fail: {retry: nowhere, max_retries: 1}\n")
    try:
        load_workflows(bad_yaml)
        print("  validates retry targets      : NOT CAUGHT")
        fails += 1
    except WorkflowError as exc:
        ok = "nowhere" in str(exc)
        print(f"  validates retry targets      : {'ok' if ok else 'FAILED'}")
        fails += (not ok)

    print("-" * 58)
    print("ALL CHECKS PASSED" if fails == 0 else f"{fails} CHECK(S) FAILED")
    return 0 if fails == 0 else 1


_USAGE = """\
workflow.py -- workflow engine for the BCI Agent

  python workflow.py --selftest
      Run all engine checks with fake tools. No hardware needed.

  python workflow.py --list [workflows.yaml]
      List the workflows defined in the file.

  python workflow.py --describe NAME [workflows.yaml]
      Print the steps and gates of one workflow.

  python workflow.py --validate [workflows.yaml]
      Check the file for problems without running anything.
"""


def main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(_USAGE)
        return 0
    cmd = argv[1]

    if cmd == "--selftest":
        return _selftest()

    if cmd == "--validate":
        path = argv[2] if len(argv) > 2 else DEFAULT_WORKFLOWS
        try:
            wfs = load_workflows(path)
        except WorkflowError as exc:
            print(exc)
            return 1
        print(f"{path}: {len(wfs)} workflow(s), no problems found")
        for w in wfs.values():
            gates = sum(1 for s in w.steps if s.type == "condition")
            print(f"  {w.name:<20} {len(w.steps):>2} steps, {gates} gate(s)")
        return 0

    if cmd == "--list":
        path = argv[2] if len(argv) > 2 else DEFAULT_WORKFLOWS
        runner = WorkflowRunner(path)
        if not runner.workflows:
            return 1
        for w in runner.list():
            print(f"{w['name']:<20} {w['steps']:>2} steps  {w['description']}")
        return 0

    if cmd == "--describe":
        if len(argv) < 3:
            print(_USAGE)
            return 1
        path = argv[3] if len(argv) > 3 else DEFAULT_WORKFLOWS
        runner = WorkflowRunner(path)
        print(runner.describe(argv[2]))
        return 0

    print(_USAGE)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv))