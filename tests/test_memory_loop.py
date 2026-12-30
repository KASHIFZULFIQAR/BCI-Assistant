"""Past-request recall and SSVEP learning, on a temporary database."""
import os, sys, tempfile, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import memory
from pamla import PamlaLoop, Percept

d = tempfile.mkdtemp()
store = memory.MemoryStore(os.path.join(d, "t.db"))
mem = types.SimpleNamespace(store=store)
adapter = memory.ParameterAdapter(store)
mem.review = adapter.review_subject
agent = types.SimpleNamespace(backend=types.SimpleNamespace(memory=mem),
                              messages=[{"role": "system", "content": "sys"}])
events = []
loop = PamlaLoop(agent, lambda *a, **k: events.append((a, k)), learning="apply")
percept = lambda sid: Percept(**{**{f: None for f in Percept.__dataclass_fields__},
                                 "text": "hi", "subject_id": sid, "lang": "en"})

store.log_episode(subject_id="A", lang="en", route="chat", workflow="", user_text="check impedance",
                  tools=[], ok=True, duration_s=1, answer="", learned=[])
loop.recall_history(percept("A")); loop.recall_history(percept("A"))
assert len(agent.messages) == 2 and "check impedance" in agent.messages[1]["content"]
agent.messages.append({"role": "user", "content": "private to A"})
loop.recall_history(percept("B"))
assert agent.messages == [{"role": "system", "content": "sys"}]
loop.recall_on = False
loop.recall_history(percept("A"))
assert len(agent.messages) == 1

def session(correct):
    s = store.start_session(subject_id="A", paradigm="ssvep", device_id="x", montage="PO7", fs=250,
                            window_sec=2.5, confidence_margin=0.3, z_min=4, n_targets=16,
                            condition="predictive", workflow_name="t")
    for i in range(12):
        store.record_trial(memory.Trial(**trial(s, i, correct)))
    store.finalize_session(s.session_id)

def trial(s, i, correct):
    import dataclasses
    v = dict(session_id=s.session_id, trial_index=i, index=i, intended="A",
             selected="A" if i < correct else "B", committed=True, confidence=0.5,
             z=5.0, z_score=5.0, duration=2.5, duration_sec=2.5, reason="")
    return {f.name: v[f.name] for f in dataclasses.fields(memory.Trial) if f.name in v}

for n in range(3):
    session(correct=5)
    import time; time.sleep(1.1)
    loop.learn(percept("A"), None)
rows = store.get_adaptations("A", limit=10)
assert rows and rows[0]["applied"], rows
print("OK  recall, subject isolation, off switch, learning recorded:",
      rows[0]["param"], rows[0]["old_value"], "->", rows[0]["new_value"])
