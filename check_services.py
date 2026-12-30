"""
Functional check of the running app's four services:   python check_services.py

1. Start the app in one terminal:   python BCI_Assistent.py
2. In a second terminal, same folder and same Python:   python check_services.py

Each step really calls the service and prints what came back. No headset is needed: without one the
impedance steps report "failed" or "no device", which still proves the service answers.
"""
import asyncio
import json
import sys
import os
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
results = []


def report(ok, name, detail=""):
    results.append(ok)
    print(f"{'OK  ' if ok else 'FAIL'} {name:30} {detail}")


# 1. RAG ------------------------------------------------------------------------------------
print("1. RAG  (search the documents and papers)")
try:
    import rag_engine
    hits = rag_engine.search_papers("when is the safety gate rejected, how many red electrodes", k=3)
    sources = [h["source"] for h in hits]
    report(bool(hits), "search_papers", f"top: {sources[0]} p.{hits[0]['page']}  score {hits[0]['score']}" if hits else "no result")
    report("safety_gate.md" in sources, "finds docs/safety_gate.md", f"sources: {sources}")
    if hits:
        print(f"       passage: {hits[0]['text'][:110]!r}...")
except Exception as exc:
    report(False, "search_papers", str(exc)[:200])

# 2. A2A ------------------------------------------------------------------------------------
print("\n2. A2A  (Device Agent, port 9001)")
try:
    from a2a import A2AClient, A2AError
    c = A2AClient("http://127.0.0.1:9001", timeout=40)
    card = c.card()
    report(card.get("protocolVersion") == "0.3.0", "agent card", f"{card['name']}, skills: {[s['id'] for s in card['skills']]}")
    r = c.send("check_impedance")
    report(r["state"] in ("completed", "failed"), "skill check_impedance",
           f"state={r['state']}  passed={r['data'].get('passed')}  {r['text'][:90]}")
    r = c.send("run_ssvep", {"condition": "plain"})
    report(r["state"] in ("completed", "rejected", "failed"), "skill run_ssvep (gated)",
           f"state={r['state']}  {r['text'][:90]}")
    if r["state"] == "rejected":
        print("       the safety gate refused to open the speller: correct when the electrodes are bad")
    try:
        c.rpc("nope/method", {})
        report(False, "unknown method refused")
    except A2AError as e:
        report("-32601" in str(e), "unknown method refused", str(e))
except Exception as exc:
    report(False, "A2A Device Agent", f"{exc}  (is BCI_Assistent.py running?)")

# 3. AG-UI ----------------------------------------------------------------------------------
print("\n3. AG-UI  (event stream, port 9002)")
try:
    body = json.dumps({"threadId": "check", "runId": "check-1",
                       "messages": [{"role": "user", "content": "you stupid idiot"}]}).encode()
    req = urllib.request.Request("http://127.0.0.1:9002/agent", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        events = [json.loads(l[6:]) for l in resp.read().decode("utf8").split("\n\n") if l.startswith("data: ")]
    types = [e["type"] for e in events]
    report(types[0] == "RUN_STARTED" and types[-1] == "RUN_FINISHED", "run lifecycle", " > ".join(dict.fromkeys(types)))
    steps = [e["stepName"] for e in events if e["type"] == "STEP_STARTED"]
    report(steps == ["perception", "planning", "action", "memory", "learning"], "five PAMLA steps", ", ".join(steps))
    text = "".join(e.get("delta", "") for e in events if e["type"] == "TEXT_MESSAGE_CONTENT")
    report(bool(text), "reply text", text[:70])
except urllib.error.HTTPError as exc:
    report(False, "AG-UI run", f"HTTP {exc.code} ({'the agent is busy, try again' if exc.code == 409 else 'see README'})")
except Exception as exc:
    report(False, "AG-UI run", f"{exc}  (is BCI_Assistent.py running?)")

# 4. MCP ------------------------------------------------------------------------------------
print("\n4. MCP  (tools, port 8765)")
try:
    from fastmcp import Client

    async def go():
        async with Client("http://127.0.0.1:8765/mcp") as cl:
            names = sorted(t.name for t in await cl.list_tools())
            res = (await cl.call_tool("check_impedance", {})).data
            return names, res
    names, res = asyncio.run(go())
    report(names == ["check_impedance", "run_ssvep"], "tool list", str(names))
    report("state" in res, "tool check_impedance", f"state={res.get('state')}  {str(res.get('message', ''))[:80]}")
except ImportError:
    report(False, "MCP client", f'fastmcp missing for this Python: "{sys.executable}" -m pip install fastmcp')
except Exception as exc:
    report(False, "MCP server", f"{exc}  (is BCI_Assistent.py running, and fastmcp installed for its Python?)")

print(f"\n{results.count(False)} FAIL of {len(results)} checks.")
sys.exit(1 if False in results else 0)
