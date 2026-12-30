"""Run:  python tests/test_pamla.py      (fake agent, no LLM, no hardware)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

import os, tempfile, time, unittest
from types import SimpleNamespace as NS

import memory as memory_mod
import safety
from pamla import STAGES, PamlaLoop


class Route(NS):
    pass


class FakeStore:
    def __init__(self): self.meta, self.sessions, self.episodes = {}, [], []
    def get_meta(self, k, d=""): return self.meta.get(k, d)
    def set_meta(self, k, v): self.meta[k] = v
    def list_sessions(self, *a, **k): return list(self.sessions)
    def log_episode(self, **kw): self.episodes.append(kw)


class FakeMemory:
    def __init__(self): self.store, self.reviews = FakeStore(), []
    def review(self, sid, par, defaults):
        self.reviews.append((sid, par, defaults))
        return [NS(line=lambda: "WINDOW_SEC: 2.5 -> 2.7 (accuracy low)")]


class FakeAgent:
    def __init__(self, kind="chat"):
        self.kind = kind
        self.memory = FakeMemory()
        self.backend = NS(device=object(), subject_id="S01", memory=self.memory,
                          t_knowledge=lambda q, k=3: {"found": 1, "results": [{"title": "ssvep.md", "text": "FBCCA is training free."}]})
        self.router = NS(route=lambda t: Route(kind=self.kind, reason="test", workflow="impedance_check"))
        self._turn_tools = []
        self.seen = []

    def _run_workflow_route(self, route, text): return "workflow done"

    def _llm_loop(self, text):
        self.seen.append(text); self._turn_tools.append("get_status"); return "llm answer"


def make(kind="chat", learning="apply"):
    ev = []
    agent = FakeAgent(kind)
    return agent, ev, PamlaLoop(agent, lambda k, t="", **p: ev.append((k, t, p)), learning=learning)


class Pamla(unittest.TestCase):
    def test_five_stages_in_order(self):
        agent, ev, loop = make("chat")
        self.assertEqual(loop.run("hello there"), "llm answer")
        started = [p["stage"] for k, t, p in ev if k == "stage" and p["status"] == "started"]
        finished = [p["stage"] for k, t, p in ev if k == "stage" and p["status"] == "finished"]
        self.assertEqual(started, list(STAGES)); self.assertEqual(finished, list(STAGES))

    def test_bad_words_never_reach_llm(self):
        agent, ev, loop = make("chat")
        ans = loop.run("you stupid idiot")
        self.assertIn("respectful", ans); self.assertEqual(agent.seen, [])
        self.assertEqual(agent.memory.store.episodes[0]["route"], "refuse")

    def test_workflow_route(self):
        agent, ev, loop = make("workflow")
        self.assertEqual(loop.run("check impedance"), "workflow done")
        self.assertEqual(agent.memory.store.episodes[0]["tools"], ["workflow:impedance_check"])

    def test_knowledge_route_adds_sources(self):
        agent, ev, loop = make("knowledge")
        loop.run("what is ssvep")
        self.assertIn("[ssvep.md]", agent.seen[0]); self.assertIn("cite the name", agent.seen[0])

    def test_gate_hint_only_when_relevant(self):
        safety._LAST.update({"state": "reset", "time": time.time(), "red": ["PO7", "PO3"], "reasons": []})
        agent, ev, loop = make("chat")
        loop.run("start ssvep"); self.assertIn("REJECTED", agent.seen[-1])
        loop.run("what time is it"); self.assertNotIn("REJECTED", agent.seen[-1])
        safety._LAST.clear()

    def test_episode_logged(self):
        agent, ev, loop = make("chat")
        loop.run("检查一下状态")
        e = agent.memory.store.episodes[0]
        self.assertEqual((e["lang"], e["route"], e["tools"], e["ok"]), ("zh", "chat", ["get_status"], True))
        self.assertGreaterEqual(e["duration_s"], 0)

    def test_learning_once_per_session(self):
        agent, ev, loop = make("chat")
        loop.run("hi"); self.assertEqual(agent.memory.reviews, [])            # no finished session yet
        agent.memory.store.sessions = [{"session_id": "S01-ssvep-1"}]
        loop.run("hi"); self.assertEqual(len(agent.memory.reviews), 1)
        self.assertEqual(agent.memory.reviews[0][2]["WINDOW_SEC"], 2.5)
        loop.run("hi"); self.assertEqual(len(agent.memory.reviews), 1)        # same session: not again
        agent.memory.store.sessions = [{"session_id": "S01-ssvep-2"}]
        loop.run("hi"); self.assertEqual(len(agent.memory.reviews), 2)
        self.assertTrue(any(k == "learning" for k, t, p in ev))

    def test_learning_off(self):
        agent, ev, loop = make("chat", learning="off")
        agent.memory.store.sessions = [{"session_id": "x"}]
        loop.run("hi"); self.assertEqual(agent.memory.reviews, [])

    def test_failure_is_remembered_and_raised(self):
        agent, ev, loop = make("chat")
        agent._llm_loop = lambda t: (_ for _ in ()).throw(RuntimeError("boom"))
        with self.assertRaises(RuntimeError): loop.run("hi")
        e = agent.memory.store.episodes[0]; self.assertEqual(e["ok"], False); self.assertIn("boom", e["answer"])


class RealMemory(unittest.TestCase):
    def test_episodes_table(self):
        # Windows cannot delete a folder while SQLite still has its file open, so the store is
        # always closed first and the folder is removed afterwards (errors there are not a failure).
        import shutil
        d = tempfile.mkdtemp()
        store = memory_mod.MemoryStore(os.path.join(d, "t.db"))
        try:
            store.log_episode(subject_id="S01", lang="en", route="chat", workflow="", user_text="hi",
                              tools=["get_status"], ok=True, duration_s=1.2, answer="ok", learned=[])
            rows = store.list_episodes(); self.assertEqual(rows[0]["tools"], '["get_status"]')
            store.set_meta("k", "v"); self.assertEqual(store.get_meta("k"), "v")
        finally:
            store.close()
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
