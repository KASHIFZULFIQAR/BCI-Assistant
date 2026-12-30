"""
Minimal A2A (Agent2Agent) server and client, protocol version 0.3.0, standard library only.

Transport   JSON-RPC 2.0 over HTTP, preferred transport "JSONRPC"
Discovery   GET /.well-known/agent-card.json   (legacy alias: /.well-known/agent.json)
Methods     message/send, tasks/get, tasks/cancel
            message/stream, push-notification methods -> UnsupportedOperationError (-32004)
            because the card declares streaming=false and pushNotifications=false.

The server only binds to 127.0.0.1 by default and refuses browser requests (any request
with an Origin header) unless the origin is listed in A2A_ALLOW_ORIGIN. If the environment variable A2A_TOKEN is
set, every JSON-RPC call must send `Authorization: Bearer <token>`, and the card
advertises that scheme.

A "skill" is a plain Python function that takes keyword arguments and returns a dict.
It may return {"status": "rejected", ...} (safety gate said no) or {"status": "error", ...};
these become the A2A task states "rejected" and "failed". Anything else is "completed".
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

PROTOCOL_VERSION = "0.3.0"
DEFAULT_PORT = 9001
CARD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_card.json")

# JSON-RPC and A2A error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700, -32600, -32601, -32602, -32603)
TASK_NOT_FOUND, TASK_NOT_CANCELABLE, PUSH_NOT_SUPPORTED, UNSUPPORTED_OPERATION = (
    -32001, -32002, -32003, -32004)

SkillFn = Callable[..., Dict[str, Any]]


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_card(path: str = CARD_FILE) -> Dict[str, Any]:
    with open(path, encoding="utf8") as fh:
        return json.load(fh)


# ======================================================================
# SERVER
# ======================================================================
class A2AServer:
    """
    Serve one agent.

    Args:
        skills: {skill_id: function}. skill_id must match a skill `id` in the card.
        text_router: optional function(text) -> (skill_id, args) or None, used when the
            message has text but no explicit {"skill": ...} data part.
    """

    def __init__(self, skills: Dict[str, SkillFn],
                 card: Optional[Dict[str, Any]] = None,
                 text_router: Optional[Callable[[str], Optional[tuple]]] = None,
                 host: str = "127.0.0.1", port: int = DEFAULT_PORT,
                 token: Optional[str] = None) -> None:
        self.skills = dict(skills)
        self.text_router = text_router
        self.host, self.port = host, port
        self.token = token if token is not None else os.environ.get("A2A_TOKEN", "")
        #: browser origins allowed to call the agent (default none; set A2A_ALLOW_ORIGIN)
        self.allow_origins = [o.strip() for o in os.environ.get("A2A_ALLOW_ORIGIN", "").split(",")
                              if o.strip()]
        self._card = card or load_card()
        self._tasks: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # -- card ----------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def card(self) -> Dict[str, Any]:
        c = copy.deepcopy(self._card)
        c["protocolVersion"] = PROTOCOL_VERSION
        c["url"] = self.url + "/"
        c.setdefault("preferredTransport", "JSONRPC")
        if self.token:
            c["securitySchemes"] = {"bearer": {"type": "http", "scheme": "bearer"}}
            c["security"] = [{"bearer": []}]
        return c

    # -- lifecycle -----------------------------------------------------
    def start(self) -> "A2AServer":
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:       # keep the console quiet
                pass

            def _send(self, code: int, body: Dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path in ("/.well-known/agent-card.json", "/.well-known/agent.json"):
                    self._send(200, server.card())
                elif self.path == "/health":
                    self._send(200, {"status": "ok"})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                # Read the body first: answering while it is unread makes Windows reset the
                # connection, and the client then never sees the status code.
                try:
                    n = min(int(self.headers.get("Content-Length", "0")), 1_000_000)
                except ValueError:
                    n = 0
                raw_body = self.rfile.read(n) if n else b""
                # A web page in the user's browser must not be able to drive the headset.
                origin = self.headers.get("Origin")
                if origin and origin not in server.allow_origins:
                    self._send(403, {"jsonrpc": "2.0", "id": None,
                                     "error": {"code": -32000, "message": "origin not allowed"}})
                    return
                if server.token and self.headers.get("Authorization", "") != f"Bearer {server.token}":
                    self._send(401, {"jsonrpc": "2.0", "id": None,
                                     "error": {"code": -32000, "message": "unauthorized"}})
                    return
                try:
                    req = json.loads(raw_body or b"{}")
                except (ValueError, json.JSONDecodeError):
                    self._send(200, _err(None, PARSE_ERROR, "invalid JSON"))
                    return
                self._send(200, server.handle(req))

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = self._httpd.server_address[1]          # port 0 -> the real port
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True,
                                        name="a2a-server")
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()

    # -- JSON-RPC ------------------------------------------------------
    def handle(self, req: Any) -> Dict[str, Any]:
        if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or "method" not in req:
            return _err(req.get("id") if isinstance(req, dict) else None,
                        INVALID_REQUEST, "not a JSON-RPC 2.0 request")
        rid, method, params = req.get("id"), req["method"], req.get("params") or {}
        try:
            if method == "message/send":
                return _ok(rid, self._message_send(params))
            if method == "tasks/get":
                return self._tasks_get(rid, params)
            if method == "tasks/cancel":
                return self._tasks_cancel(rid, params)
            if method in ("message/stream", "tasks/resubscribe") or \
                    method.startswith("tasks/pushNotificationConfig"):
                return _err(rid, UNSUPPORTED_OPERATION, f"{method} is not supported")
            return _err(rid, METHOD_NOT_FOUND, f"unknown method {method}")
        except _RpcError as e:
            return _err(rid, e.code, e.message)
        except Exception as e:                              # never crash the server
            return _err(rid, INTERNAL_ERROR, f"{type(e).__name__}: {e}")

    def _message_send(self, params: Dict[str, Any]) -> Dict[str, Any]:
        msg = params.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("parts"), list):
            raise _RpcError(INVALID_PARAMS, "params.message.parts is required")
        skill_id, args, text = None, {}, ""
        for part in msg["parts"]:
            kind = part.get("kind")
            if kind == "data" and isinstance(part.get("data"), dict):
                skill_id = part["data"].get("skill") or skill_id
                args = part["data"].get("args") or args
            elif kind == "text":
                text += part.get("text", "")
        if skill_id is None and text and self.text_router:
            routed = self.text_router(text)
            if routed:
                skill_id, args = routed
        if skill_id is None:
            return self._message("I can run: " + ", ".join(sorted(self.skills))
                                 + ". Send a data part {\"skill\": ..., \"args\": {...}} or a short text.",
                                 msg.get("contextId"))
        if skill_id not in self.skills:
            raise _RpcError(INVALID_PARAMS, f"unknown skill '{skill_id}'")

        task_id, ctx = str(uuid.uuid4()), msg.get("contextId") or str(uuid.uuid4())
        try:
            result = self.skills[skill_id](**(args if isinstance(args, dict) else {}))
        except TypeError as e:
            raise _RpcError(INVALID_PARAMS, f"bad arguments for {skill_id}: {e}")
        except Exception as e:
            result = {"status": "error", "message": f"{type(e).__name__}: {e}"}
        state = {"rejected": "rejected", "error": "failed"}.get(
            str(result.get("status", "")), "completed")
        summary = str(result.get("message") or result.get("summary") or f"{skill_id}: {state}")
        task = {
            "kind": "task", "id": task_id, "contextId": ctx,
            "status": {"state": state, "timestamp": _now(),
                       "message": self._message(summary, ctx, role="agent")},
            "artifacts": [{"artifactId": str(uuid.uuid4()), "name": skill_id,
                           "parts": [{"kind": "text", "text": summary},
                                     {"kind": "data", "data": result}]}],
            "history": [msg],
        }
        with self._lock:
            self._tasks[task_id] = task
            while len(self._tasks) > 200:
                self._tasks.popitem(last=False)
        return task

    def _tasks_get(self, rid: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(params.get("id", ""))
        return _ok(rid, task) if task else _err(rid, TASK_NOT_FOUND, "task not found")

    def _tasks_cancel(self, rid: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            task = self._tasks.get(params.get("id", ""))
        if not task:
            return _err(rid, TASK_NOT_FOUND, "task not found")
        return _err(rid, TASK_NOT_CANCELABLE, f"task is already {task['status']['state']}")

    @staticmethod
    def _message(text: str, ctx: Optional[str], role: str = "agent") -> Dict[str, Any]:
        return {"kind": "message", "role": role, "messageId": str(uuid.uuid4()),
                "contextId": ctx, "parts": [{"kind": "text", "text": text}]}


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _ok(rid: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def _err(rid: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


# ======================================================================
# CLIENT
# ======================================================================
class A2AError(RuntimeError):
    pass


class A2AClient:
    """Talk to an A2A agent. `send(skill, args)` returns the task as a small dict."""

    def __init__(self, base_url: str = f"http://127.0.0.1:{DEFAULT_PORT}",
                 token: Optional[str] = None, timeout: float = 60.0) -> None:
        self.base = base_url.rstrip("/")
        self.token = token if token is not None else os.environ.get("A2A_TOKEN", "")
        self.timeout = timeout

    def _open(self, req: urllib.request.Request) -> Any:
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf8"))
        except urllib.error.HTTPError as e:
            raise A2AError(f"HTTP {e.code} from the agent") from e
        except (urllib.error.URLError, OSError) as e:
            raise A2AError(f"agent not reachable at {self.base}: {e}") from e

    def card(self) -> Dict[str, Any]:
        return self._open(urllib.request.Request(self.base + "/.well-known/agent-card.json"))

    def available(self) -> bool:
        try:
            self.card()
            return True
        except A2AError:
            return False

    def rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps({"jsonrpc": "2.0", "id": str(uuid.uuid4()),
                           "method": method, "params": params}).encode("utf8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        resp = self._open(urllib.request.Request(self.base + "/", data=body, headers=headers))
        if "error" in resp:
            raise A2AError(f"{resp['error']['code']}: {resp['error']['message']}")
        return resp["result"]

    def send(self, skill: Optional[str] = None, args: Optional[Dict[str, Any]] = None,
             text: Optional[str] = None) -> Dict[str, Any]:
        """Send one task. Returns {"state", "text", "data", "task_id"}."""
        parts: List[Dict[str, Any]] = []
        if text:
            parts.append({"kind": "text", "text": text})
        if skill:
            parts.append({"kind": "data", "data": {"skill": skill, "args": args or {}}})
        msg = {"kind": "message", "role": "user", "messageId": str(uuid.uuid4()), "parts": parts}
        res = self.rpc("message/send", {"message": msg})
        if res.get("kind") == "message":                     # plain reply, no task
            return {"state": "completed", "text": res["parts"][0].get("text", ""),
                    "data": {}, "task_id": None}
        art = (res.get("artifacts") or [{}])[0].get("parts", [])
        return {"state": res["status"]["state"],
                "text": next((p["text"] for p in art if p.get("kind") == "text"), ""),
                "data": next((p["data"] for p in art if p.get("kind") == "data"), {}),
                "task_id": res["id"]}
