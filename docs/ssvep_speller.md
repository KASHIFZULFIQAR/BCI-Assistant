# SSVEP speller - how it works in this project

## Paradigm
SSVEP (steady-state visually evoked potential): the user looks at a target that flickers at a fixed
frequency, and the visual cortex responds at that frequency and its harmonics. The response is
strongest over occipital and parieto-occipital electrodes, here PO7, PO3, PO4 and the parietal channels.

## Screen
- A 4x4 grid of 16 targets, flickering at 8.0 to 15.5 Hz in 0.5 Hz steps (one frequency per slot).
  The frequencies never move; only the labels change.
- Bottom row on every screen: NEXT, BACK, DELETE, SPACE.
- Letter screen: 12 characters per page, 3 pages: A-L, M-X, and Y-Z with 0-9. NEXT and BACK turn the page.
- Predictive condition: choosing a letter switches to a word screen with 12 predicted words for what
  has been spelled (for example T gives THANK, THANKS, TODAY ...). More letters narrow the list.
  NEXT shows more predictions and BACK returns to the letters. Choosing a word types it and a space.
- Manual baseline (manual_speller.py, condition "plain"): the same grid and pages, no predictions.

## Signal processing
- Each decision uses a 2.5 s window of EEG and a 2.5 s stimulus.
- Pre-processing: 50 Hz notch (if the upstream service has not applied one) and a 6-40 Hz band-pass
  (eeg_filters.py).
- Decoder: filter-bank CCA (FBCCA) with 3 harmonics and 4 sub-bands inside the 6-40 Hz band.
  It needs no calibration session, which is why there is no calibration step.
- A 2.5 s window resolves frequencies about 0.4 Hz apart, and the targets are 0.5 Hz apart, so
  neighbouring targets are close to the limit. Accuracy has to be measured on real data.

## Confidence gate
A selection is committed only if the winning target clears two gates: the margin over the runner-up
(CONFIDENCE_MARGIN 0.1) and a z-score (Z_MIN 4.0). Otherwise nothing is typed. The gates are never
loosened automatically. Trials with artifacts are rejected.

## Learning
After enough completed sessions the adapter may adjust window length and gates for a subject, within
published bounds, in small steps, and every change is logged. It may only tighten a confidence gate.
Set PAMLA_LEARNING=off to keep parameters fixed, for example during a user study.
