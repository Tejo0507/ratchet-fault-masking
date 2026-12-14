# E26 protocol: floored ratchet reference (RATCHET-2XF)

Fixed on 15 Dec 2026 at about 01:15, before any E26 run.

## Why

RATCHET's reference is the running minimum of the slow EWMA. Over a long healthy run it keeps sinking into the noise floor. This has three effects:

- the healthy statistic m − r grows, so the thresholds grow;
- plain ramps are detected later than by the frozen monitor (E2LFR: 190 vs 175 cycles);
- the wear-rate estimate is biased (E23, E25).

A floor stops the sinking:

  r_t = max( min(r_{t−1}, m_slow,t), −c·σ_slow ),   σ_slow = √(a_slow/(2 − a_slow))  (white-noise sd of the slow EWMA in calibration-σ units).

The reference still never rises except at a re-arm (r ← max(m_mid, −c·σ_slow)), so Proposition 1 (no absorption) is untouched. c = ∞ is RATCHET-2X; c = 0 keeps the reference at the calibration mean except after re-arms. The thresholds are recalibrated by the same bootstrap with the floor in place.

## Stage 1: synthetic selection of c ∈ {0, 1, 2, 3, ∞}

- **Data:** 4 white-noise columns, calibration 400 rows, horizon 1500, 40 repetitions per scenario.
- **Scenarios:**
  1. ramp 0.005 σ/cycle on column 0 from cycle 300;
  2. bump: +3 σ on column 0 for cycles 150-200, then ramp 0.005 from 400;
  3. harmless dip and return: −2 σ on all columns from 100 to 600;
  4. healthy.
- **Selection:**
  - **Eligible:** healthy alarm rate (streams with any alarm) ≤ that of c = ∞ + 0.05; bump median delay ≤ 1.1 × c = ∞'s; ramp detection 40/40.
  - **Rule:** among eligible c, choose the smallest median ramp delay; ties go to the larger c.
  - **Stop:** if the selected c's ramp delay is not at least 5% below c = ∞'s, stop. The floor is then reported as a dead end, and stage 2 is not run.

## Stage 2: test (only if stage 1 selects a finite c)

**Runs.** RATCHET-2X with the selected floor (`--r2-floor c`), E16 settings, in new folders:

- E2LFR (80 runs), E2LFRZ (20), E8_bump6 (40), E12_local_j1-j6 (60) and E12_return (10) → `E26_*`;
- ME-AD f1 and f2 → `E26_meadf1`, `E26_meadf2`.

**Hypotheses (against RATCHET-2X at the default, from E16/E19/E22 runs):**

- **F1 (no masking).** Every wear run is detected; ME-AD 5/5 each.
- **F2 (faster on plain ramps).** The median delay on E2LFR is below RATCHET-2X's 190.
- **F3 (no loss elsewhere).** The median delays on E8_bump6 and local wear are ≤ 1.05 × RATCHET-2X's (173.5, 149.5).
- **F4 (healthy).** ≤ 2/20 slope-0 streams alarm.
- **F5 (reported, no threshold).** Harmless-return streams with any alarm; ME-AD false alarms per 1000.

If F1-F4 hold, RATCHET-2XF replaces RATCHET-2X as the main detector. Otherwise the floor is reported as an ablation.

## Addendum (about 01:25, after the floor proposition was written, before any stage-2 result was read)

The floor proposition (Prop. 9), together with Prop. 4, predicts a **cost**. When a harmless drop persists and wear then rises from the bottom, the floored monitor counts the rise only from −c·σ_slow, so it should be slower than RATCHET-2X.

- **Run:** E7R_dip2 settings (`--dip 2 --dip-at 20 --slopes 0.0005 0.0002`, 10 streams, 40 runs) with the floor → `E26_dip2`.
- **F6 (predicted cost).** RATCHET-2XF's median delay on E7R_dip2 is larger than RATCHET-2X's.
- **Reported:** detection count, and the median delay against frozen's on the same streams.

F6 is a prediction of a weakness. If it holds, the trade-off is reported. It does not count against F1-F4.
