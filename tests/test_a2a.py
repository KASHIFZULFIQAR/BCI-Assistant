"""Run:  python tests/test_a2a.py      (uses a fake headset; no hardware needed)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

import json
import unittest
import urllib.error
import urllib.request

from a2a import A2AClient, A2AError, A2AServer, load_card
from device_agent import build_skills, text_router
from safety import check_safety_gate

GOOD = {"P7": 3000, "P3": 4000, "Pz": 2500, "P4": 4500, "P8": 3500, "PO7": 3000, "PO3": 4000, "PO4": 3500}
BAD = {**GOOD, "PO7": 30000, "PO3": 31000}                    # two red visual electrodes


class FakeBackend:
    def __init__(self, imp):
        self.imp, self.started = imp, []

    def t_safety_gate(self, seconds=3.0):
        g = check_safety_gate(self.imp).to_dict()
        g["message"] = check_safety_gate(self.imp).message("en")
        return g

    def t_run_ssvep(self, **kw):
        self.started.append(kw)
        return {"status": "started"}


def serve(imp, token=""):
    be = FakeBackend(imp)
    srv = A2AServer(build_skills(be), text_router=text_router, port=0, token=token).start()
    return be, srv, A2AClient(srv.url, token=token)


class Protocol(unittest.TestCase):
    def test_card(self):
        be, srv, c = serve(GOOD)
        card = c.card(); srv.stop()
        self.assertEqual(card["protocolVersion"], "0.3.0")
        self.assertEqual({s["id"] for s in card["skills"]}, {"check_impedance", "run_ssvep"})
        self.assertTrue(card["url"].endswith(f":{srv.port}/"))
        for key in ("name", "description", "version", "capabilities", "defaultInputModes",
                    "defaultOutputModes", "skills"):
            self.assertIn(key, card)

    def test_card_file_matches_skills(self):
        self.assertEqual({s["id"] for s in load_card()["skills"]}, set(build_skills(FakeBackend(GOOD))))

    def test_check_impedance_completed(self):
        be, srv, c = serve(BAD)
        r = c.send("check_impedance"); srv.stop()
        self.assertEqual(r["state"], "completed")                 # the measurement worked
        self.assertFalse(r["data"]["passed"])

    def test_gate_rejects_run_ssvep(self):
        be, srv, c = serve(BAD)
        r = c.send("run_ssvep", {"condition": "plain"}); srv.stop()
        self.assertEqual(r["state"], "rejected")
        self.assertEqual(be.started, [])                          # speller never opened

    def test_gate_passes_run_ssvep(self):
        be, srv, c = serve(GOOD)
        r = c.send("run_ssvep", {"target_text": "HELLO", "condition": "predictive"}); srv.stop()
        self.assertEqual(r["state"], "completed")
        self.assertEqual(len(be.started), 1)
        self.assertEqual(be.started[0]["target_text"], "HELLO")

    def test_text_tasks_chinese_and_english(self):
        be, srv, c = serve(GOOD)
        a, b = c.send(text="检查阻抗"), c.send(text="please check impedance")
        srv.stop()
        self.assertTrue(a["data"]["passed"] and b["data"]["passed"])

    def test_errors(self):
        be, srv, c = serve(GOOD)
        with self.assertRaises(A2AError): c.rpc("nope/method", {})
        with self.assertRaises(A2AError): c.send("no_such_skill")
        with self.assertRaises(A2AError): c.rpc("message/stream", {})
        with self.assertRaises(A2AError): c.rpc("tasks/get", {"id": "x"})
        with self.assertRaises(A2AError): c.send("run_ssvep", {"condition": "weird", "bogus": 1})
        srv.stop()

    def test_bad_condition_value(self):
        be, srv, c = serve(GOOD)
        r = c.send("run_ssvep", {"condition": "weird"}); srv.stop()
        self.assertEqual(r["state"], "failed")

    def test_tasks_get_and_cancel(self):
        be, srv, c = serve(GOOD)
        r = c.send("check_impedance")
        self.assertEqual(c.rpc("tasks/get", {"id": r["task_id"]})["status"]["state"], "completed")
        with self.assertRaises(A2AError): c.rpc("tasks/cancel", {"id": r["task_id"]})
        srv.stop()

    def test_token(self):
        be, srv, _ = serve(GOOD, token="s3cret")
        with self.assertRaises(A2AError): A2AClient(srv.url, token="wrong").send("check_impedance")
        self.assertEqual(A2AClient(srv.url, token="s3cret").send("check_impedance")["state"], "completed")
        self.assertIn("securitySchemes", A2AClient(srv.url).card())
        srv.stop()

    def test_browser_origin_refused(self):
        be, srv, _ = serve(GOOD)
        req = urllib.request.Request(srv.url + "/", data=b'{"jsonrpc":"2.0","id":1,"method":"message/send","params":{}}',
                                     headers={"Content-Type": "text/plain", "Origin": "http://evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as c: urllib.request.urlopen(req)
        srv.stop(); self.assertEqual(c.exception.code, 403); self.assertEqual(be.started, [])

    def test_wire_format(self):
        be, srv, _ = serve(GOOD)
        body = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "message/send", "params": {"message": {
            "role": "user", "messageId": "m1", "parts": [{"kind": "data", "data": {"skill": "check_impedance"}}]}}}).encode()
        resp = json.loads(urllib.request.urlopen(urllib.request.Request(
            srv.url + "/", data=body, headers={"Content-Type": "application/json"})).read())
        srv.stop()
        self.assertEqual(resp["id"], 7)
        self.assertEqual(resp["result"]["kind"], "task")
        self.assertEqual(resp["result"]["status"]["state"], "completed")


class Mcp(unittest.TestCase):
    def test_tools_go_through_a2a(self):
        try:
            import asyncio
            from fastmcp import Client
            from mcp_server import a2a_caller, build_server
        except ImportError:
            self.skipTest("fastmcp not installed")
        be, srv, _ = serve(BAD)

        async def go():
            async with Client(build_server(a2a_caller(srv.url))) as c:
                names = {t.name for t in await c.list_tools()}
                imp = (await c.call_tool("check_impedance", {})).data
                run = (await c.call_tool("run_ssvep", {"condition": "plain"})).data
                return names, imp, run
        names, imp, run = asyncio.run(go()); srv.stop()
        self.assertEqual(names, {"check_impedance", "run_ssvep"})
        self.assertFalse(imp["passed"])
        self.assertEqual(run["state"], "rejected")
        self.assertEqual(be.started, [])


if __name__ == "__main__":
    unittest.main()
