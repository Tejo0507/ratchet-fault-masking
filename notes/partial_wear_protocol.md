# E20 protocol: wear on 2 or 3 joints at once

Fixed on 15 Dec 2026 at about 00:15, before any E20 run.

## Why

E19 tested attribution only at the extremes, one joint or all joints. The peer contrast d_i = z_i − med_{k≠i} z_k still passes joint i's wear when at most ⌊(J−2)/2⌋ = 2 of the other J−1 = 5 joints also wear. The median of 5 values with at most 2 raised is bounded by the unworn values. With 3 worn joints, each worn joint has 2 worn peers, so the median is still unworn.

## Runs (voraus replicated, 10 streams, no-task, slope 0.0005, as E12_local)

- **Worn sets:** {1,2}, {3,4}, {5,6} (pairs) and {1,2,3}, {4,5,6} (triples), giving 50 runs per monitor.
- **Monitors:** RATCHET-2X (`--augment`), RATCHET-2 (plain) and frozen.
- **Folders:** `E20_wear_<joints>`.

## Hypotheses

- **W1 (no masking).** RATCHET-2X detects 50/50.
- **W2 (attribution).** The first alarm names one of the worn joints in ≥ 45/50 runs. Chance is 2/6 for pairs and 3/6 for triples, about 20/50.
- **W3 (speed).** Over the 50 runs, RATCHET-2X's median delay ≤ RATCHET-2's.
- **Reported without a hypothesis:** the peer/raw split of the first alarm, for pairs and for triples.
