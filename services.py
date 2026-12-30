"""
Background services started by BCI_Assistent.py, so that running that one file is enough.

    A2A Device Agent   127.0.0.1:9001   (device_agent.py, started by the agent itself)
    AG-UI events       127.0.0.1:9002   (agui.py, started by the agent itself)
    MCP server         127.0.0.1:8765   start_mcp()      needs `pip install fastmcp`
    RAG index          papers/ + docs/  start_rag_build() needs the RAG packages (see README)

Every service is optional and fails quietly with one console line, so a missing package
never stops the assistant. Switches: MCP_ENABLED=0, RAG_AUTOBUILD=0.
"""
from __future__ import annotations

import os
import threading
from typing import Optional


def warm_up() -> threading.Thread:
    """Import the slow libraries in the background so the window opens straight away."""
    def run() -> None:
        for name in ("openai", "scipy.signal", "eeg_filters"):
            try:
                __import__(name)
            except Exception:
                pass

    t = threading.Thread(target=run, daemon=True, name="warm-up")
    t.start()
    return t


def start_mcp(a2a_url: str, port: int = 8765) -> Optional[threading.Thread]:
    """Serve check_impedance and run_ssvep as MCP tools (streamable HTTP) in a thread."""
    if os.getenv("MCP_ENABLED", "1") == "0":
        return None
    import importlib.util
    if importlib.util.find_spec("fastmcp") is None:
        import sys
        print(f"[mcp] fastmcp is not installed for {sys.executable}; MCP server not started. "
              f"Run:  \"{sys.executable}\" -m pip install fastmcp")
        return None

    def run() -> None:                       # the heavy fastmcp import happens off the main thread
        try:
            from mcp_server import a2a_caller, build_server
            build_server(a2a_caller(a2a_url)).run(
                transport="http", host="127.0.0.1", port=port, show_banner=False)
        except Exception as exc:
            print(f"[mcp] stopped: {exc}")

    t = threading.Thread(target=run, daemon=True, name="mcp-server")
    t.start()
    print(f"[mcp] MCP server on http://127.0.0.1:{port}/mcp")
    return t


def start_rag_build() -> Optional[threading.Thread]:
    """Build or refresh the paper index in the background so the first question is fast."""
    if os.getenv("RAG_AUTOBUILD", "1") == "0":
        return None
    try:
        import rag_engine
    except Exception:
        return None
    eng = rag_engine.get_engine()
    try:
        st = eng.status()
    except Exception:
        return None
    if st.get("index_current") or not (st.get("pdfs_in_folder") or st.get("documents_in_folder")):
        return None

    def run() -> None:
        try:
            print("[rag] building the paper index in the background "
                  "(the first time this downloads the embedding model, about 220 MB)...")
            rep = eng.build()
            print(f"[rag] index ready: {rep.get('chunks', '?')} passages from "
                  f"{rep.get('pdfs', 0)} PDFs and {rep.get('documents', 0)} documents")
            if rep.get("no_text"):
                print(f"[rag] no text found (scanned?): {', '.join(rep['no_text'])}")
        except Exception as exc:
            print(f"[rag] index not built: {exc}")

    t = threading.Thread(target=run, daemon=True, name="rag-build")
    t.start()
    return t
