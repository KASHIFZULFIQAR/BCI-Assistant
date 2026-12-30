# Safety gate - rules and reasons

The gate lives in code (safety.py), inside the tools and the Device Agent. The language model cannot
skip it. Numbers are in the units shown on the BHB impedance page (its list is labelled "*10 ohm").

## Colours
- Green: 0 to 5000. Good contact.
- Yellow: above 5000 up to 20000. Usable. Yellow never blocks a session.
- Red: above 20000. Poor contact. Above 50000 is treated as "not touching the skin".

## Decision (dry electrodes)
- WORK: up to 4 red electrodes in total, and at most 1 red visual electrode (PO7, PO3, PO4, PO8).
  The assistant starts and names any red or yellow electrodes as a warning.
- RESET (reject): 5 or more red electrodes, or 2 or more red visual electrodes, or fewer than 8 valid
  readings. The assistant does not start, names the red electrodes, and tells the user to part the hair,
  press or re-seat them, and measure again.
- A missing or invalid reading counts as a failure, because an electrode that cannot be measured
  cannot be called safe.

## Where it is enforced
- check_impedance and run_ssvep in the Device Agent (A2A). run_ssvep measures first and returns the
  task state "rejected" without opening the speller when the gate fails.
- The impedance check, the one-click start and the SSVEP and quick-record workflows.
- The limits are in safety_limits.json; every measurement is appended to gate_log.jsonl.

## Why these limits
They are a starting point chosen for dry electrodes, not a proven optimum. A pilot with 0 to 5 red
electrodes, recording accuracy for each count, is the evidence needed to justify or change them.
Fix the limits before collecting the main data.

## Decoder gate
Separately from impedance, the SSVEP decoder commits a selection only when its confidence margin and
z-score pass (see ssvep_speller.md). Low-confidence decoding is rejected, not guessed.
