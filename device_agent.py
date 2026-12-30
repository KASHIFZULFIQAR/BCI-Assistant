"""
The Device Agent: a small A2A agent that is the only thing allowed to touch the headset.

It runs inside the assistant process (so there is exactly one owner of the Bluetooth /
station connection) and serves two skills on http://127.0.0.1:9001 :

    check_impedance   measure, then apply the safety gate (safety.py)
    run_ssvep         measure, apply the gate, and ONLY IF it passes open the speller

The main assistant, and the MCP server (mcp_server.py), call these skills over A2A, so
the safety gate cannot be skipped by the language model.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from a2a import A2AServer, DEFAULT_PORT

CONDITIONS = ("predictive", "plain")


def build_skills(backend: Any) -> Dict[str, Callable[..., Dict[str, Any]]]:
    """Wrap the existing backend functions as A2A skills."""

    def check_impedance(seconds: float = 3.0) -> Dict[str, Any]:
        try:
            out = dict(backend.t_safety_gate(seconds=float(seconds)))
        except Exception as exc:                      # no device, station off, ...
            return {"status": "error", "message": f"Could not measure impedance: {exc}"}
        out["status"] = "completed"                   # the measurement worked; see "passed"
        out.setdefault("message", "")
        return out

    def run_ssvep(target_text: str = "", condition: str = "predictive",
                  subject_id: Optional[str] = None, seconds: float = 3.0) -> Dict[str, Any]:
        if condition not in CONDITIONS:
            return {"status": "error", "message": f"condition must be one of {CONDITIONS}"}
        gate = check_impedance(seconds)
        if gate.get("status") == "error":
            return gate
        if not gate.get("passed"):
            return {"status": "rejected", "message": gate.get("message", "safety gate rejected"),
                    "gate": {k: gate.get(k) for k in
                             ("passed", "state", "red", "yellow", "red_visual", "reasons")}}
        started = dict(backend.t_run_ssvep(target_text=target_text, condition=condition,
                                           subject_id=subject_id))
        if started.get("status") == "refused":
            started["status"] = "rejected"
        started["gate"] = {k: gate.get(k) for k in ("passed", "state", "red", "yellow")}
        started.setdefault("message", "SSVEP speller started.")
        return started

    return {"check_impedance": check_impedance, "run_ssvep": run_ssvep}


def text_router(text: str):
    """Very small router for plain-text tasks (Chinese or English)."""
    t = text.lower()
    if "ssvep" in t or "speller" in t or "拼写" in t:
        return "run_ssvep", {}
    if "impedance" in t or "阻抗" in t or "electrode" in t or "电极" in t:
        return "check_impedance", {}
    return None


def start_device_agent(backend: Any, port: int = DEFAULT_PORT) -> Optional[A2AServer]:
    """Start the agent in a background thread. Returns None if the port is taken."""
    try:
        server = A2AServer(build_skills(backend), text_router=text_router, port=port).start()
    except OSError as exc:
        print(f"[a2a] Device Agent not started on port {port}: {exc}")
        return None
    print(f"[a2a] Device Agent listening on {server.url}  (card: /.well-known/agent-card.json)")
    return server
