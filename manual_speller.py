"""
Step 5 -- the manual baseline (control condition).

The same 4x4 grid, the same 3 pages, the same NEXT / BACK / DELETE / SPACE, the same
flicker frequencies, filters, 2.5 s window and confidence gate as the predictive speller.
The ONLY difference: no word prediction. You spell letter by letter.

That makes the comparison fair: any difference in selections per character or in
characters per minute comes from the predictions, not from the interface.

    python manual_speller.py --subject S01 --text "HELLO WORLD"
    python manual_speller.py --selftest
"""
from __future__ import annotations

import argparse
import sys

from ssvep_speller import Layout, LBL_BACK, LBL_DEL, LBL_NEXT, LBL_SPACE, run_speller

CONDITION = "plain"          # recorded with the session so the two arms can be compared


def check_baseline() -> None:
    """The baseline must never show predictions, whatever is spelled."""
    lay = Layout(predictor=None)
    for ch in "HELLO":
        lay.apply(ch)
        assert lay.screen == "letter" and not lay.candidates, "prediction leaked into baseline"
    assert [s.label for s in lay.slots[12:]] == [LBL_NEXT, LBL_BACK, LBL_DEL, LBL_SPACE]
    assert lay.typed == "HELLO"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Letter-by-letter SSVEP speller, no predictions.")
    ap.add_argument("--subject", default="S00", help="subject id")
    ap.add_argument("--text", default="", help="target text to copy-spell (needed to score accuracy)")
    ap.add_argument("--max-trials", type=int, default=0, help="0 = until the text is finished")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)

    check_baseline()
    if a.selftest:
        print("manual baseline ok: 4x4 grid, 3 pages, no predictions")
        return 0
    if not a.text:
        print("Note: without --text no accuracy is recorded (free spelling).")
    result = run_speller(block=True, condition=CONDITION, subject_id=a.subject,
                         target_text=a.text, max_trials=a.max_trials)
    print(result)
    return 0 if result.get("status") in ("closed", "opened") else 1


if __name__ == "__main__":
    sys.exit(main())
