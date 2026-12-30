"""Run:  python tests/test_safety.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root

import unittest
from safety import check_safety_gate as gate, screen_input

# page units (the BHB page list is "*10 ohm": 5000 = 50 kohm real)
GOOD = {"P7": 3000, "P3": 4000, "Pz": 2500, "P4": 4500,
        "P8": 3500, "PO7": 3000, "PO3": 4000, "PO4": 3500}


def with_red(*names, v=30000):
    return {**GOOD, **{n: v for n in names}}


class Gate(unittest.TestCase):
    def test_all_green(self):         self.assertTrue(gate(GOOD).passed)
    def test_yellow_never_blocks(self):
        d = {k: 15000 for k in GOOD}
        r = gate(d); self.assertTrue(r.passed); self.assertEqual(len(r.yellow), 8)
    def test_boundaries(self):
        r = gate({**GOOD, "P7": 5000, "P3": 20000})
        self.assertEqual((r.green.count("P7"), r.yellow.count("P3"), len(r.red)), (1, 1, 0))
    def test_four_red_nonvisual_ok(self):
        self.assertTrue(gate(with_red("P7", "P3", "Pz", "P4")).passed)
    def test_five_red_rejects(self):
        r = gate(with_red("P7", "P3", "Pz", "P4", "P8")); self.assertFalse(r.passed)
        self.assertEqual(r.rules_failed, ["R1"]); self.assertEqual(r.state, "reset")
    def test_one_red_visual_ok(self):  self.assertTrue(gate(with_red("PO7")).passed)
    def test_two_red_visual_rejects(self):
        r = gate(with_red("PO7", "PO3")); self.assertEqual(r.rules_failed, ["R2"])
    def test_four_red_two_visual(self):
        self.assertFalse(gate(with_red("P7", "P3", "PO7", "PO4")).passed)
    def test_open_contact_named_first(self):
        r = gate(with_red("P7", "P3", "Pz", "P4", "P8")); r2 = gate({**with_red("P7","P3","Pz","P4","P8"), "P7": 60000})
        self.assertEqual(r2.open_contact, ["P7"]); self.assertTrue(r2.reasons[0].startswith("not touching"))
    def test_missing_rejects(self):    self.assertFalse(gate({k: v for k, v in GOOD.items() if k != "P8"}).passed)
    def test_none_rejects(self):       self.assertFalse(gate({**GOOD, "P8": None}).passed)
    def test_inf_is_red(self):         self.assertEqual(gate({**GOOD, "P7": float("inf")}).red, ["P7"])
    def test_case_insensitive(self):   self.assertTrue(gate({k.lower(): v for k, v in GOOD.items()}).passed)
    def test_custom_limits(self):
        self.assertFalse(gate(with_red("P7", "P3", "Pz"), {"max_red": 2}).passed)
    def test_messages(self):
        r = gate(with_red("PO7", "PO3"))
        self.assertIn("PO7", r.message("en")); self.assertIn("拒绝", r.message("zh"))
        self.assertIn("red: PO7", gate(with_red("PO7")).message("en"))


class Words(unittest.TestCase):
    def test_blocked(self):
        for t in ("you fucking idiot", "f u c k", "sh1t", "你这个傻逼", "他 妈 的"):
            self.assertIsNotNone(screen_input(t), t)
    def test_clean(self):
        for t in ("check impedance", "class assessment", "检查阻抗", "SSVEP 怎么用"):
            self.assertIsNone(screen_input(t), t)


if __name__ == "__main__":
    unittest.main()
