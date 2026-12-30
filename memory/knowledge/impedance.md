category: fix
# Electrode impedance

High impedance means poor contact between electrode and scalp. It adds noise,
line interference and drift, and it is the single most common cause of a failed
session.

Read the threshold from the device manifest rather than assuming a number.
Devices declare their own good and warning limits.

If an electrode is too high:
1. Part the hair under the electrode so metal touches scalp, not hair.
2. Add conductive gel or re-wet the sponge.
3. Press and rotate the electrode gently for a few seconds.
4. Re-measure. If it stays high after three attempts, check the cable and the
   reference electrode; a bad reference makes every channel look bad at once.

Never start a recording that failed the impedance gate. Data collected over a
bad electrode cannot be repaired afterwards.
