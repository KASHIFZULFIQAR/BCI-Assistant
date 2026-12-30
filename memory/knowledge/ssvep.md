category: domain
# SSVEP paradigm

Steady-state visually evoked potentials appear when a subject looks at a target
flickering at a fixed frequency. The visual cortex produces activity at that
frequency and its harmonics, strongest over occipital and parieto-occipital
electrodes.

Decoding uses filter-bank canonical correlation analysis (FBCCA), which is
training free. No calibration session is required, which is why the SSVEP
workflow has no calibration step.

Requirements: PO7, PO3, PO4, PO8 or equivalent posterior electrodes.
Typical performance: high information transfer rate, dependent on stable gaze.
Limitation: gaze dependent. A subject who cannot fixate reliably will see lower accuracy; report that honestly.

Flicker frequencies must be separated by at least 0.5 Hz for a four second
window to distinguish them. Frequencies closer than that cannot be told apart
and will corrupt any accuracy measurement.
