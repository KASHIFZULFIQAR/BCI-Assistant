"""
Check THIS computer's setup:   python check_system.py

tests/run_all.py proves the code works with fake devices. This script checks the real things the
app needs: the Python and packages, the API key, the BHB station, your papers, the microphone, and
(if the app is running) its three background services. Nothing is started or changed.
"""
import importlib
import json
import os
import socket
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
rows = []


def add(status, name, detail=""):
    rows.append(status)
    print(f"{status:5} {name:34} {detail}")


def has(mod):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        return False


def get(url, timeout=2):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read()


def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


print(f"Python: {sys.executable}  ({sys.version.split()[0]})\n")

# 1. packages ---------------------------------------------------------------------------
required = {"customtkinter": "the window", "httpx": "network", "numpy": "signal math", "scipy": "filters",
            "yaml": "workflows (PyYAML)", "openai": "language model client", "dotenv": ".env file",
            "speech_recognition": "voice input", "websockets": "headset stream"}
optional = {"pyaudio": "microphone", "pygame": "speller screen", "edge_tts": "Chinese/English voice",
            "pyttsx3": "offline voice", "fastmcp": "MCP server", "langchain_community": "RAG",
            "langchain_text_splitters": "RAG", "faiss": "RAG index", "pypdf": "reading PDFs",
            "fastembed": "RAG embeddings"}
for mod, why in required.items():
    add("OK" if has(mod) else "FAIL", f"package {mod}", "" if has(mod) else f"needed for {why}")
for mod, why in optional.items():
    add("OK" if has(mod) else "WARN", f"package {mod}", "" if has(mod) else f"missing: {why}")
missing = [m for m in list(required) + list(optional) if not has(m)]
if missing:
    print(f'\n      Install into THIS Python:  "{sys.executable}" -m pip install -r requirements.txt\n')

# 2. files and key ----------------------------------------------------------------------
env = os.path.join(ROOT, ".env.example")
key = ""
if os.path.exists(env):
    for line in open(env, encoding="utf8", errors="ignore"):
        if line.strip().startswith("DEEPSEEK_API_KEY="):
            key = line.split("=", 1)[1].strip()
add("OK" if key and "your_key" not in key else "FAIL", "DEEPSEEK_API_KEY in .env",
    "" if key and "your_key" not in key else "copy .env.example to .env and add your key")
for f in ("mindshuttle.json", "workflows.yaml", "words.txt", "safety_limits.json", "agent_card.json"):
    add("OK" if os.path.exists(os.path.join(ROOT, f)) else "FAIL", f"file {f}")
pdfs = [p for p in os.listdir(os.path.join(ROOT, "papers")) if p.lower().endswith(".pdf")] \
    if os.path.isdir(os.path.join(ROOT, "papers")) else []
add("OK" if pdfs else "WARN", "PDF papers in papers/", f"{len(pdfs)} found" + ("" if len(pdfs) == 20 else " (you planned 20)"))
try:
    import rag_engine
    st = rag_engine.get_engine().status()
    add("OK" if st.get("index_current") else "WARN", "RAG index", "up to date" if st.get("index_current")
        else "not built yet; starts by itself when the app runs and the packages are installed")
except Exception as exc:
    add("WARN", "RAG index", str(exc)[:70])

# 3. hardware side ----------------------------------------------------------------------
try:
    status, _ = get("http://127.0.0.1:8001/web/index.html", 2)
    add("OK", "BHB EEGSuite station :8001", "reachable")
except Exception:
    add("WARN", "BHB EEGSuite station :8001", "not running (start it before measuring)")
try:
    import pyaudio
    pa = pyaudio.PyAudio()
    n = sum(1 for i in range(pa.get_device_count()) if pa.get_device_info_by_index(i).get("maxInputChannels", 0) > 0)
    pa.terminate()
    add("OK" if n else "WARN", "microphone", f"{n} input device(s)")
except Exception:
    add("WARN", "microphone", "PyAudio not available")

# 4. services of the running app -----------------------------------------------------------
print()
for name, port, path in (("A2A Device Agent", 9001, "/.well-known/agent-card.json"),
                         ("AG-UI events", 9002, "/health")):
    if port_open(port):
        try:
            _, body = get(f"http://127.0.0.1:{port}{path}")
            extra = json.loads(body).get("name", "") if port == 9001 else ""
            add("OK", f"{name} :{port}", f"running {extra}".strip())
        except Exception as exc:
            add("FAIL", f"{name} :{port}", f"port open but not answering: {exc}")
    else:
        add("INFO", f"{name} :{port}", "app is not running (start BCI_Assistent.py, then run this again)")
add("OK" if port_open(8765) else "INFO", "MCP server :8765", "running" if port_open(8765) else "not running")

fails, warns = rows.count("FAIL"), rows.count("WARN")
print(f"\n{fails} FAIL, {warns} WARN.  " + ("Fix the FAIL lines first." if fails else
      "Ready to run." if not warns else "Runs, but the WARN items limit some features."))
sys.exit(1 if fails else 0)
