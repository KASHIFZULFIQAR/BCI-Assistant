# MindShuttle headset (BHB-EEG) - device facts

This file describes the MindShuttle setup as it is configured in this project (mindshuttle.json,
manifest id mindshuttle_v1, vendor BHB, model MindShuttle). It states only what the project
configuration says. Anything else about the hardware should be confirmed with the vendor.

## Connection
- The headset is reached through the vendor's station program, BHB EEGSuite (the web page shows version v3.5.10).
- The station runs on the same computer: HTTP at 127.0.0.1:8001, with WebSocket paths /ws/eeg for EEG
  and /ws/impedance for impedance. The impedance page is http://127.0.0.1:8001/web/index.html#impedance.
- If the station is not running, nothing can be measured. The page then shows "not connected"
  (未连接) and every electrode reads "--".
- Capabilities in the manifest: scan, connect, impedance, eeg_stream, record, export, trigger.
  Unsupported: tdcs.

## Signal
- Sampling rate: 500 Hz.
- Montage (9 electrode positions): P7, P3, Pz, P4, P8, PO7, PO3, PO4, PO8. The device records 8 channels
  at a time (default P7, P3, Pz, P4, P8, PO7, PO3, PO4). Which electrodes are recorded, and in which
  order, is chosen on the station's device page (topographic map) and applied to the system.
- PO8 is therefore a real electrode position. Whether it is recorded in a session depends on that
  channel selection. Its exact role is not stated in the project configuration.
- The impedance reading has the 8 channels plus an extra label, BIAS.
- Constraints: channels are locked while streaming; switching the channel mode requires a disconnect.

## Impedance page and units
- The page colours the electrodes: green 0-5000, yellow 5000-20000, red above 20000.
- The impedance list on the page is labelled "*10 ohm", which suggests each displayed number is
  ten times smaller than the real ohm value. This has not been confirmed on a live reading, so
  check one electrode before quoting real kilo-ohm values in a paper.
- The assistant keeps all gate limits in the page's own numbers.

## Dry electrodes
The headset is used with dry electrodes, which usually read higher impedance than gel electrodes.
That is why the project's safety gate allows yellow and a few red electrodes (see safety_gate.md).
