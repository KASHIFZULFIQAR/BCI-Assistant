"""
MCP server (fastmcp) exposing `check_impedance` and `run_ssvep` as MCP tools.

The tools do not touch the headset. They forward to the Device Agent over A2A, so the
safety gate and the single device owner stay in one place.

    pip install fastmcp
    python mcp_server.py                        # stdio, for an MCP client such as Claude Desktop
    python mcp_server.py --http --port 8765     # streamable HTTP on 127.0.0.1
"""
from __future__ import annotations

import argparse
from typing import Any, Callable, Dict, Literal, Optional

from fastmcp import FastMCP

from a2a import A2AClient, DEFAULT_PORT

Call = Callable[[str, Dict[str, Any]], Dict[str, Any]]


def a2a_caller(url: str, token: Optional[str] = None) -> Call:
    client = A2AClient(url, token)

    def call(skill: str, args: Dict[str, Any]) -> Dict[str, Any]:
        r = client.send(skill=skill, args=args)
        return {"state": r["state"], "message": r["text"], **r["data"]}
    return call


def build_server(call: Call) -> FastMCP:
    mcp = FastMCP("BCI Device")

    @mcp.tool
    def check_impedance(seconds: float = 3.0) -> Dict[str, Any]:
        """Measure the 8 dry-electrode impedances and apply the safety gate.
        Green is 0-5000, yellow 5000-20000, red above 20000 (page units, x10 ohm).
        'passed' is False when 5 or more electrodes are red or 2 or more visual
        electrodes (PO7, PO3, PO4) are red."""
        return call("check_impedance", {"seconds": seconds})

    @mcp.tool
    def run_ssvep(target_text: str = "",
                  condition: Literal["predictive", "plain"] = "predictive",
                  subject_id: str = "S00") -> Dict[str, Any]:
        """Open the 3-page 4x4 SSVEP speller. Impedance is measured first and the
        speller does NOT start (state 'rejected') if the safety gate fails.
        condition 'plain' is the baseline without word prediction."""
        return call("run_ssvep", {"target_text": target_text, "condition": condition,
                                  "subject_id": subject_id})

    return mcp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--agent-url", default=f"http://127.0.0.1:{DEFAULT_PORT}")
    ap.add_argument("--http", action="store_true", help="serve over HTTP instead of stdio")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = build_server(a2a_caller(args.agent_url))
    if args.http:
        server.run(transport="http", host="127.0.0.1", port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
