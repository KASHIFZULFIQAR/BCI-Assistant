"""
AG-UI event stream for the BCI assistant.

AG-UI is the protocol between an agent and a user interface: the agent streams typed JSON
events (run started, text, tool call, step, state, run finished) and any front-end can draw
them. This module turns the assistant's internal events (BUS in BCI_Assistent.py) into
AG-UI events and serves them over Server-Sent Events, standard library only.

    POST /agent    body = AG-UI RunAgentInput  {"threadId", "runId", "messages": [...]}
                   -> text/event-stream; the run happens, its events stream back
    GET  /events   observer stream: every run, including the ones started from the desktop GUI
    GET  /health

Event types used (all camelCase fields, as in the AG-UI spec):
    RUN_STARTED, RUN_FINISHED, RUN_ERROR
    STEP_STARTED, STEP_FINISHED            the five PAMLA stages
    TEXT_MESSAGE_START / _CONTENT / _END   the final reply
    TOOL_CALL_START / _ARGS / _END, TOOL_CALL_RESULT
    STATE_SNAPSHOT                         task state (submitted, working, completed, failed ...)
    CUSTOM                                 status, input_required, user_interrupt, learning

Safety of a local server that can start a headset: it binds to 127.0.0.1, refuses any browser
request whose Origin is not listed in AGUI_ALLOW_ORIGIN (comma separated; default none), and
requires `Authorization: Bearer <AGUI_TOKEN>` when that variable is set. It runs one agent run
at a time and answers 409 while another run is working.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

DEFAULT_PORT = 9002

# event types
RUN_STARTED, RUN_FINISHED, RUN_ERROR = "RUN_STARTED", "RUN_FINISHED", "RUN_ERROR"
STEP_STARTED, STEP_FINISHED = "STEP_STARTED", "STEP_FINISHED"
TEXT_START, TEXT_CONTENT, TEXT_END = ("TEXT_MESSAGE_START", "TEXT_MESSAGE_CONTENT",
                                      "TEXT_MESSAGE_END")
TOOL_START, TOOL_ARGS, TOOL_END, TOOL_RESULT = ("TOOL_CALL_START", "TOOL_CALL_ARGS",
                                                "TOOL_CALL_END", "TOOL_CALL_RESULT")
STATE_SNAPSHOT, CUSTOM = "STATE_SNAPSHOT", "CUSTOM"
TERMINAL = (RUN_FINISHED, RUN_ERROR)


def _ts() -> int:
    return int(time.time() * 1000)


class Translator:
    """
    Stateful converter, one per stream: internal AgentEvent -> list of AG-UI events.

    Events are accepted as (kind, text, payload) so this module does not import the app.
    Guarantees: RUN_STARTED first, nothing after RUN_FINISHED / RUN_ERROR, every
    TEXT_MESSAGE_START and TOOL_CALL_START and STEP_STARTED is closed.
    """

    def __init__(self, thread_id: str = "gui", run_id: Optional[str] = None) -> None:
        self.thread_id, self.run_id = thread_id, run_id
        self.started = False
        self.finished = False
        self.errored = False
        self._open_tools: Dict[str, List[str]] = {}     # tool name -> open toolCallIds (FIFO)
        self._open_steps: List[str] = []

    def _ev(self, type_: str, **fields: Any) -> Dict[str, Any]:
        return {"type": type_, "timestamp": _ts(), **fields}

    def _ensure_started(self, out: List[Dict[str, Any]], run_id: Optional[str]) -> None:
        if not self.started:
            self.started = True
            self.run_id = self.run_id or run_id or str(uuid.uuid4())
            out.append(self._ev(RUN_STARTED, threadId=self.thread_id, runId=self.run_id))

    def translate(self, kind: str, text: str = "", payload: Optional[Dict[str, Any]] = None
                  ) -> List[Dict[str, Any]]:
        payload = payload or {}
        out: List[Dict[str, Any]] = []
        if self.finished:
            return out
        if kind == "run_start":
            self._ensure_started(out, payload.get("task_id"))
            return out
        self._ensure_started(out, payload.get("task_id"))

        if kind == "stage":
            name = payload.get("stage", text)
            if payload.get("status") == "started":
                self._open_steps.append(name)
                out.append(self._ev(STEP_STARTED, stepName=name))
            else:
                if name in self._open_steps:
                    self._open_steps.remove(name)
                out.append(self._ev(STEP_FINISHED, stepName=name))

        elif kind == "tool_call_start":
            name = payload.get("tool", "tool")
            tid = str(uuid.uuid4())
            self._open_tools.setdefault(name, []).append(tid)
            out.append(self._ev(TOOL_START, toolCallId=tid, toolCallName=name))
            out.append(self._ev(TOOL_ARGS, toolCallId=tid,
                                delta=json.dumps(payload.get("args", {}), ensure_ascii=False,
                                                 default=str)))

        elif kind == "tool_call_end":
            name = payload.get("tool", "tool")
            ids = self._open_tools.get(name) or []
            if ids:
                tid = ids.pop(0)
                out.append(self._ev(TOOL_END, toolCallId=tid))
                out.append(self._ev(TOOL_RESULT, messageId=str(uuid.uuid4()), toolCallId=tid,
                                    role="tool",
                                    content=payload.get("result") or json.dumps(
                                        {"ok": bool(payload.get("ok", True))})))

        elif kind == "state_change":
            out.append(self._ev(STATE_SNAPSHOT, snapshot={
                "taskId": payload.get("task_id"), "taskState": payload.get("state"),
                "note": payload.get("note", "")}))

        elif kind == "text_message":
            out.append(self._ev(CUSTOM, name="status", value=text))
        elif kind == "input_required":
            out.append(self._ev(CUSTOM, name="input_required",
                                value={"message": text, "options": payload.get("options")}))
        elif kind == "user_interrupt":
            out.append(self._ev(CUSTOM, name="user_interrupt", value=text))
        elif kind == "learning":
            out.append(self._ev(CUSTOM, name="learning", value={"lines": payload.get("lines", [])}))

        elif kind == "answer":
            mid = str(uuid.uuid4())
            out.append(self._ev(TEXT_START, messageId=mid, role="assistant"))
            for i in range(0, len(text), 80):
                out.append(self._ev(TEXT_CONTENT, messageId=mid, delta=text[i:i + 80]))
            out.append(self._ev(TEXT_END, messageId=mid))

        elif kind == "error":
            self._close_open(out)
            self.errored = self.finished = True
            out.append(self._ev(RUN_ERROR, message=text or "error", code="agent_error"))

        elif kind == "run_end":
            if not self.errored:
                self._close_open(out)
                self.finished = True
                out.append(self._ev(RUN_FINISHED, threadId=self.thread_id, runId=self.run_id,
                                    result={"state": payload.get("state")}))
        return out

    def _close_open(self, out: List[Dict[str, Any]]) -> None:
        for name, ids in self._open_tools.items():
            for tid in ids:
                out.append(self._ev(TOOL_END, toolCallId=tid))
        self._open_tools.clear()
        for step in reversed(self._open_steps):
            out.append(self._ev(STEP_FINISHED, stepName=step))
        self._open_steps.clear()


def last_user_text(run_input: Dict[str, Any]) -> str:
    """The newest user message of a RunAgentInput (string content or a list of parts)."""
    for m in reversed(run_input.get("messages") or []):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(p.get("text", "") for p in c
                                if isinstance(p, dict) and p.get("type") == "text")
    return ""


def sse(event: Dict[str, Any]) -> bytes:
    return ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode("utf8")


class AguiServer:
    """
    Args:
        send_fn: function(text) -> str that runs one agent turn (BCIAgent.send).
        bus: the app's event bus (needs subscribe / unsubscribe).
        busy_fn: optional () -> bool, True while a run started elsewhere (the GUI) is working.
    """

    def __init__(self, send_fn: Callable[[str], str], bus: Any,
                 busy_fn: Optional[Callable[[], bool]] = None,
                 host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                 token: Optional[str] = None, allow_origins: Optional[List[str]] = None) -> None:
        self.send_fn, self.bus, self.busy_fn = send_fn, bus, busy_fn
        self.host, self.port = host, port
        self.token = token if token is not None else os.environ.get("AGUI_TOKEN", "")
        env = os.environ.get("AGUI_ALLOW_ORIGIN", "")
        self.allow_origins = allow_origins if allow_origins is not None else \
            [o.strip() for o in env.split(",") if o.strip()]
        self._run_lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> "AguiServer":
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _deny(self) -> bool:
                origin = self.headers.get("Origin")
                if origin and origin not in srv.allow_origins:
                    self._json(403, {"error": "origin not allowed"})
                    return True
                if srv.token and self.headers.get("Authorization", "") != f"Bearer {srv.token}":
                    self._json(401, {"error": "unauthorized"})
                    return True
                return False

            def _json(self, code: int, body: Dict[str, Any]) -> None:
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _cors(self) -> None:
                origin = self.headers.get("Origin")
                if origin and origin in srv.allow_origins:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")

            def _stream_headers(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._cors()
                self.end_headers()

            def do_OPTIONS(self) -> None:
                if self._deny():
                    return
                self.send_response(204)
                self._cors()
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.end_headers()

            def do_GET(self) -> None:
                if self._deny():
                    return
                if self.path == "/health":
                    self._json(200, {"status": "ok"})
                elif self.path == "/events":
                    srv._observe(self)
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                # Read the body first: answering (even with an error) while it is unread makes
                # Windows reset the connection, and the client then never sees the status code.
                try:
                    n = min(int(self.headers.get("Content-Length", "0")), 1_000_000)
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n else b""
                if self._deny():
                    return
                if self.path != "/agent":
                    self._json(404, {"error": "not found"})
                    return
                try:
                    run_input = json.loads(raw_body or b"{}")
                except (ValueError, json.JSONDecodeError):
                    self._json(400, {"error": "invalid JSON"})
                    return
                text = last_user_text(run_input).strip()
                if not text:
                    self._json(422, {"error": "no user message in messages"})
                    return
                srv._run(self, run_input, text)

        self._httpd = ThreadingHTTPServer((self.host, self.port), H)
        self.port = self._httpd.server_address[1]
        threading.Thread(target=self._httpd.serve_forever, daemon=True, name="agui-server").start()
        return self

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()

    # -- one run requested over HTTP -----------------------------------
    def _run(self, h: BaseHTTPRequestHandler, run_input: Dict[str, Any], text: str) -> None:
        if (self.busy_fn and self.busy_fn()) or not self._run_lock.acquire(blocking=False):
            h._json(409, {"error": "the agent is busy with another run"})
            return
        q: "queue.Queue[Any]" = queue.Queue()
        tr = Translator(run_input.get("threadId") or str(uuid.uuid4()),
                        run_input.get("runId") or str(uuid.uuid4()))

        def on_event(ev: Any) -> None:
            q.put((ev.kind, ev.text, ev.payload))

        self.bus.subscribe(on_event)

        def worker() -> None:
            try:
                self.send_fn(text)
            except Exception as exc:                          # send() normally handles its own
                q.put(("error", str(exc), {}))
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True, name="agui-run").start()
        h._stream_headers()
        try:
            h.wfile.write(sse({"type": RUN_STARTED, "timestamp": _ts(),
                               "threadId": tr.thread_id, "runId": tr.run_id}))
            tr.started = True
            h.wfile.flush()
            while True:
                item = q.get()
                if item is None:
                    break
                for e in tr.translate(*item):
                    h.wfile.write(sse(e))
                h.wfile.flush()
            if not tr.finished:                               # run ended without a terminal event
                for e in tr.translate("run_end", "", {"state": "completed"}):
                    h.wfile.write(sse(e))
                h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass                                              # client left; the run finishes anyway
        finally:
            self.bus.unsubscribe(on_event)
            self._run_lock.release()

    # -- observer stream -----------------------------------------------
    def _observe(self, h: BaseHTTPRequestHandler) -> None:
        q: "queue.Queue[Any]" = queue.Queue()

        def on_event(ev: Any) -> None:
            q.put((ev.kind, ev.text, ev.payload))

        self.bus.subscribe(on_event)
        tr = Translator("gui")
        h._stream_headers()
        try:
            h.wfile.write(b": connected\n\n")
            h.wfile.flush()
            while True:
                try:
                    item = q.get(timeout=15)
                except queue.Empty:
                    h.wfile.write(b": keep-alive\n\n")
                    h.wfile.flush()
                    continue
                for e in tr.translate(*item):
                    h.wfile.write(sse(e))
                h.wfile.flush()
                if tr.finished:                               # next run gets a fresh translator
                    tr = Translator("gui")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.bus.unsubscribe(on_event)


def start_agui_server(agent_send: Callable[[str], str], bus: Any,
                      busy_fn: Optional[Callable[[], bool]] = None,
                      port: int = DEFAULT_PORT) -> Optional[AguiServer]:
    try:
        srv = AguiServer(agent_send, bus, busy_fn, port=port).start()
    except OSError as exc:
        print(f"[agui] not started on port {port}: {exc}")
        return None
    print(f"[agui] AG-UI events on {srv.url}  (POST /agent, GET /events)")
    return srv
