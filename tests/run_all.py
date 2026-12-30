"""
Run every check in one go:   python tests/run_all.py

Unit tests (safety gate, A2A, RAG, PAMLA, AG-UI) and the built-in self-tests of the SSVEP speller
and the manual baseline. No headset, no internet, no API key needed. Tests that need an optional
package (fastmcp, the RAG libraries) skip themselves when it is not installed.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKS = [
    ("safety gate and bad words", ["tests/test_safety.py"]),
    ("PAMLA loop", ["tests/test_pamla.py"]),
    ("memory recall and learning", ["tests/test_memory_loop.py"]),
    ("AG-UI events", ["tests/test_agui.py"]),
    ("A2A Device Agent and MCP", ["tests/test_a2a.py"]),
    ("RAG engine", ["tests/test_rag.py"]),
    ("SSVEP speller self-test", ["ssvep_speller.py", "--selftest"]),
    ("manual baseline", ["manual_speller.py", "--selftest"]),
]


def main() -> int:
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONWARNINGS="ignore", DEEPSEEK_API_KEY="test")
    failed = []
    for name, args in CHECKS:
        t = time.time()
        cmd = [sys.executable, *args] + (["-v"] if args[0].startswith("tests/") else [])
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
        ok = r.returncode == 0
        text = (r.stderr + "\n" + r.stdout).strip().splitlines()
        marks = [i for i, line in enumerate(text) if line.startswith(("ERROR:", "FAIL:", "Traceback"))]
        tail = text[marks[0]:marks[0] + 25] if marks else text[-14:]   # start at the first error
        def _reason(line: str) -> str:
            why = line.split(" ... skipped ", 1)[1].strip()
            return why[1:-1] if len(why) > 1 and why[0] == why[-1] and why[0] in "'\"" else why
        reasons = sorted({_reason(line) for line in text if " ... skipped " in line})
        print(f"{'PASS' if ok else 'FAIL'}{' (some skipped)' if ok and reasons else ''}  "
              f"{name:34} {time.time() - t:5.1f}s")
        for why in reasons[:2]:
            print(f"      skipped because: {why}")
        if not ok:
            failed.append(name)
            print("\n".join("      " + line for line in tail))
    print("\nALL CHECKS PASSED" if not failed else f"\nFAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
