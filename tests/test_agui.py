"""Run:  python tests/test_agui.py     (real event bus + PAMLA loop + HTTP stream; fake LLM and headset)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

import json, sys, threading, time, unittest, urllib.error, urllib.request
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

for n in ("tkinter", "tkinter.colorchooser", "tkinter.font", "tkinter.messagebox", "tkinter.ttk",
          "tkinter.filedialog", "customtkinter", "tkinter.simpledialog"):
    sys.modules.setdefault(n, MagicMock())
import os
os.environ.setdefault("DEEPSEEK_API_KEY", "test")
import BCI_Assistent as app
from agui import AguiServer, Translator, last_user_text
from pamla import PamlaLoop


def make_agent(delay=0.0):
    a = app.BCIAgent.__new__(app.BCIAgent)
    a.backend = NS(device=object(), subject_id="S01", memory=None,
                   t_knowledge=lambda q, k=3: {"found": 0})
    a.router = NS(route=lambda t: NS(kind="chat", reason="test", workflow=""))
    a.dispatch = {"get_status": lambda: {"connected": True}}
    a._turn_tools = []
    a.pamla = PamlaLoop(a, app.BUS.emit)

    def llm(text):
        time.sleep(delay)
        a._run_tool("get_status", {})
        return "The headset is connected. " * 5
    a._llm_loop = llm
    return a


def post(url, body, headers=None):
    req = urllib.request.Request(url + "/agent", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=10) as r:
        return [json.loads(l[6:]) for l in r.read().decode().split("\n\n") if l.startswith("data: ")]


def check_sequence(tc, ev):
    types = [e["type"] for e in ev]
    tc.assertEqual(types[0], "RUN_STARTED"); tc.assertIn(types[-1], ("RUN_FINISHED", "RUN_ERROR"))
    tc.assertEqual(sum(t in ("RUN_FINISHED", "RUN_ERROR") for t in types), 1)
    for a, b in (("STEP_STARTED", "STEP_FINISHED"), ("TEXT_MESSAGE_START", "TEXT_MESSAGE_END"),
                 ("TOOL_CALL_START", "TOOL_CALL_END")):
        tc.assertEqual(types.count(a), types.count(b), a)


def wait_for(cond, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class Agui(unittest.TestCase):
    def setUp(self):
        # a run left over from the previous test must be finished before the next one starts
        self.assertTrue(wait_for(lambda: not app.TASKS.busy()), "a previous run is still working")

    def serve(self, agent, **kw):
        srv = AguiServer(agent.send, app.BUS, app.TASKS.busy, port=0, **kw).start()
        self.addCleanup(srv.stop)
        return srv

    def test_full_run_stream(self):
        srv = self.serve(make_agent())
        ev = post(srv.url, {"threadId": "t1", "runId": "r1", "messages": [{"id": "1", "role": "user", "content": "check status"}]})
        check_sequence(self, ev)
        types = [e["type"] for e in ev]
        self.assertEqual((ev[0]["threadId"], ev[0]["runId"]), ("t1", "r1"))
        steps = [e["stepName"] for e in ev if e["type"] == "STEP_STARTED"]
        self.assertEqual(steps, ["perception", "planning", "action", "memory", "learning"])
        tool = next(e for e in ev if e["type"] == "TOOL_CALL_START"); self.assertEqual(tool["toolCallName"], "get_status")
        res = next(e for e in ev if e["type"] == "TOOL_CALL_RESULT"); self.assertIn("connected", res["content"])
        text = "".join(e["delta"] for e in ev if e["type"] == "TEXT_MESSAGE_CONTENT")
        self.assertTrue(text.startswith("The headset is connected."))
        self.assertTrue(types.index("TOOL_CALL_RESULT") < types.index("TEXT_MESSAGE_START") < types.index("RUN_FINISHED"))
        self.assertEqual(ev[-1]["type"], "RUN_FINISHED")

    def test_bad_words_run_is_clean(self):
        srv = self.serve(make_agent())
        ev = post(srv.url, {"messages": [{"role": "user", "content": "you stupid idiot"}]})
        check_sequence(self, ev)
        self.assertIn("respectful", "".join(e.get("delta", "") for e in ev))
        self.assertFalse(any(e["type"] == "TOOL_CALL_START" for e in ev))

    def test_failure_gives_run_error(self):
        a = make_agent()
        a._llm_loop = lambda t: (_ for _ in ()).throw(RuntimeError("boom"))
        srv = self.serve(a)
        ev = post(srv.url, {"messages": [{"role": "user", "content": "hi"}]})
        check_sequence(self, ev); self.assertEqual(ev[-1]["type"], "RUN_ERROR"); self.assertIn("boom", ev[-1]["message"])

    def test_http_errors(self):
        srv = self.serve(make_agent())
        def code(body, headers=None):
            try: post(srv.url, body, headers); return 200
            except urllib.error.HTTPError as e: return e.code
        self.assertEqual(code({"messages": []}), 422)
        self.assertEqual(code({"messages": [{"role": "user", "content": "hi"}]}, {"Origin": "http://evil.example"}), 403)

    def test_token(self):
        srv = self.serve(make_agent(), token="s3cret")
        body = {"messages": [{"role": "user", "content": "hi"}]}
        with self.assertRaises(urllib.error.HTTPError) as c: post(srv.url, body)
        self.assertEqual(c.exception.code, 401)
        check_sequence(self, post(srv.url, body, {"Authorization": "Bearer s3cret"}))

    def test_allowed_origin_gets_cors(self):
        srv = self.serve(make_agent(), allow_origins=["http://localhost:3000"])
        req = urllib.request.Request(srv.url + "/agent", data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json", "Origin": "http://localhost:3000"})
        with urllib.request.urlopen(req) as r:
            self.assertEqual(r.headers["Access-Control-Allow-Origin"], "http://localhost:3000")
            r.read()                                  # let the run finish before the test ends

    def test_busy_returns_409(self):
        srv = self.serve(make_agent(delay=1.0))
        body = {"messages": [{"role": "user", "content": "hi"}]}
        t = threading.Thread(target=lambda: post(srv.url, body)); t.start()
        self.assertTrue(wait_for(app.TASKS.busy), "the first run never started")
        with self.assertRaises(urllib.error.HTTPError) as c: post(srv.url, body)
        self.assertEqual(c.exception.code, 409); t.join()

    def test_observer_sees_gui_run(self):
        agent = make_agent(); srv = self.serve(agent)
        got = []
        def watch():
            with urllib.request.urlopen(srv.url + "/events", timeout=10) as r:
                buf = ""
                while True:
                    line = r.readline().decode()
                    if not line: break
                    buf += line
                    if line.startswith("data: "):
                        got.append(json.loads(line[6:]))
                        if got[-1]["type"] in ("RUN_FINISHED", "RUN_ERROR"): return
        before = len(app.BUS._subs)
        t = threading.Thread(target=watch); t.start()
        self.assertTrue(wait_for(lambda: len(app.BUS._subs) > before), "the observer never connected")
        agent.send("what is the status")            # as if typed in the desktop window
        t.join(timeout=10); check_sequence(self, got)
        self.assertIn("STATE_SNAPSHOT", [e["type"] for e in got])


class Unit(unittest.TestCase):
    def test_message_extraction(self):
        self.assertEqual(last_user_text({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": [{"type": "text", "text": "c"}, {"type": "text", "text": "d"}]}]}), "c d")

    def test_open_tools_closed_on_error(self):
        t = Translator(); t.translate("run_start", "", {"task_id": "x"})
        t.translate("tool_call_start", "", {"tool": "a", "args": {}})
        out = t.translate("error", "bad", {})
        self.assertEqual([e["type"] for e in out], ["TOOL_CALL_END", "RUN_ERROR"])
        self.assertEqual(t.translate("run_end", "", {}), [])


if __name__ == "__main__":
    unittest.main()
