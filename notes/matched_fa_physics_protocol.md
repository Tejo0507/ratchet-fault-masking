# E17 protocol: RATCHET-2X and RATCHET-2 against frozen at matched false alarms (real ME-AD physics)

Fixed on 14 Dec 2026 at about 23:45, before any E17 run.

## Why

RATCHET-2X is faster than frozen on ME-AD physics (f1: 18 vs 69 cycles; f2: 70 vs 224) but raises more false alarms (31.4 vs 4.0 per 1000 on f1). The fair question is whether it is still faster **at frozen's false-alarm rate**.

## Method (E11's rule, applied to physics)

- **Threshold scale.** Each monitor is fitted once per seed, then every threshold is scaled by c ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0}. This is E11's grid plus 4 and 5, because the false alarms of RATCHET-2X start higher.
- **Command.** `run_owa.py --scales ...`, with outputs in `E17_meadf1_sweep` and `E17_meadf2_sweep`.
- **Point A.** Frozen at c = 1 against the other monitor at its smallest c whose false-alarm rate (per 1000 label-0 cycles) is at most frozen's, per seed. If no c matches, the monitor is taken at c = 5 and the row is marked unmatched.
- **Monitors.** frozen, ratchet2 and ratchet2 + `--augment` (RATCHET-2X). Seeds 0-4, families 1 and 2.

## Hypotheses

- **S1 (ME-AD f1).** At point A, RATCHET-2X detects 5/5 with median delay ≤ frozen's.
- **S2 (ME-AD f2).** At point A, RATCHET-2X detects 5/5 with median delay ≤ frozen's.
- **S3 (reported, no hypothesis).** The same comparison for RATCHET-2.

Both outcomes are reported. If S1 or S2 fails, the paper states that RATCHET-2X's speed on that stream comes with its false-alarm rate.
