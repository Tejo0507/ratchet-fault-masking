# OWA theory: why a one-way reference cannot mask wear, and what it costs

Plain statements with short derivations, each checked by a synthetic simulation
(`python scripts/owa_theory_sim.py`, CPU, about 1 minute; figure `notes/owa_theory.png`).
The simulation uses the frozen OWA settings (span 25, sym_span 100, beta 0.05, 200 bootstrap
replicates, block 10) on one standardised indicator with healthy noise N(0, sigma = 1). Its
vectorised engine reproduces `OneWayMonitor` scores and bootstrap thresholds exactly (checked in
the script). Unless stated otherwise: 300 replicate streams, onset at cycle 200, horizon 2000
cycles after onset, thresholds h = 3.55 (frozen), 6.83 (oneway), 3.25 (symmetric).

## Notation

- x_t: indicator, oriented so that wear moves it up; healthy noise sd sigma.
- m_t: smoothed value (EWMA, alpha = 2/26). For white noise its sd is
  sigma_eff = sigma*sqrt(alpha/(2-alpha)) = 0.20 sigma. For a ramp it lags by (1-alpha)/alpha = 12 cycles.
- r_t: reference. Statistic S_t = (m_t - r_t)/sigma_eff; alarm when S_t > h.
- Ramp: x_t = noise + s*(t - t0) for t > t0 (slope s in sigma per cycle).

## (a) Symmetric reference: visible drift is capped at s*L, hence a masking boundary

**Statement.** If the reference is an EWMA (or a window) of the data with memory L cycles, a ramp
of slope s is visible only as the constant gap s*L once the transient is over. The detector can
see the ramp for sure only if s*L > h*sigma_eff, i.e. the masking boundary is
s* = h*sigma_eff/L. Below s*, detection needs a noise excursion of size h - s*L/sigma_eff.

**Derivation.** An EWMA with weight b tracks a ramp with a constant lag (1-b)/b = L
(L = 49.5 for span 100). Apply it to m_t (itself a ramp with lag 12): r_t = m_t - s*L in steady
state, so m_t - r_t -> s*L, for every t, however long the ramp runs. Drift never accumulates.
So the miss probability over a window is P(max of the healthy statistic < h - s*L/sigma_eff),
which does not depend on how long the ramp has been running.

**Check.** Steady-state gap (mean over the last 500 cycles, 100 replicates) vs s*L:

| sym_span | L | s | measured gap | s*L |
|---|---|---|---|---|
| 50 | 24.5 | 0.001 | 0.0243 | 0.0245 |
| 50 | 24.5 | 0.01 | 0.2443 | 0.2450 |
| 100 | 49.5 | 0.001 | 0.0500 | 0.0495 |
| 100 | 49.5 | 0.01 | 0.4937 | 0.4950 |
| 200 | 99.5 | 0.001 | 0.0989 | 0.0995 |
| 200 | 99.5 | 0.01 | 0.9943 | 0.9950 |

Deterministic boundary for the settings: s* = 3.25*0.200/49.5 = 0.0132 sigma/cycle. Missed
fraction of the symmetric reference (observed vs the noise-assisted model computed from 2000
healthy streams):

| s | delta/h = s*L/(h*sigma_eff) | missed observed | missed model |
|---|---|---|---|
| 0.0005 | 0.04 | 0.76 | 0.81 |
| 0.001 | 0.08 | 0.70 | 0.71 |
| 0.002 | 0.15 | 0.45 | 0.43 |
| 0.003 | 0.23 | 0.17 | 0.15 |
| 0.005 | 0.38 | 0.01 | 0.00 |
| >= 0.0075 | >= 0.57 | 0.00-0.01 | 0.00 |

So the formula s* = h*sigma_eff/L is the point above which detection is certain; over a long
window (2000 cycles) noise lets the detector catch ramps down to about s*/3. The miss
probability then rises quickly. Below delta/h of about 0.15, most ramps are missed for good,
because a longer ramp adds no visible drift. This is the same mechanism as
notes/masking_boundary.md for the deep detectors, where "missing" also mixes masking and
chance alarms.

## (b) One-way reference: no boundary, delay of order 1/s

**Statement.** With r_t = min(r_{t-1}, m_t), the visible drift m_t - r_t grows without bound
for every s > 0. After the last benign minimum the reference stays put and the ramp adds
s*(t - t0) to the gap. A ramp of any slope is therefore detected. The delay is about
lag + (h_ow*sigma_eff - Delta)/s, where Delta is the noise drawup already present at onset (the
depth of the running minimum below the mean). The one-way threshold h_ow is larger than the
frozen h, because it must also cover healthy drawups (6.83 vs 3.55 here). So one-way is
slower than frozen by about (h_ow*sigma_eff - Delta)/(h*sigma_eff).

**Derivation.** Before onset, r is the running minimum of m, Delta below the mean (here
Delta = 0.45 sigma = 2.25 sigma_eff, measured). After onset m_t is about s*(t - t0 - 12) +
noise. The minimum can still fall a little early on, but once s*(t - t0) is larger than the
noise it stops. The gap is about s*(t - t0 - 12) + Delta, which crosses h_ow*sigma_eff at the
delay above. A frozen reference (r = 0) gives lag + h*sigma_eff/s. Both are upper bounds:
noise brings the first crossing earlier, and more so for slow ramps.

**Check (same runs as (a)).**

| s | missed frozen / oneway / symmetric | median delay frozen / oneway / symmetric | bound frozen / oneway |
|---|---|---|---|
| 0.0005 | 0.02 / 0.00 / 0.76 | 568 / 904 / 910 | 1432 / 1843 |
| 0.001 | 0.01 / 0.00 / 0.70 | 357 / 527 / 788 | 722 / 927 |
| 0.002 | 0.01 / 0.00 / 0.45 | 215 / 312 / 864 | 367 / 470 |
| 0.005 | 0.01 / 0.00 / 0.01 | 111 / 153 / 264 | 154 / 195 |
| 0.01 | 0.02 / 0.01 / 0.01 | 70 / 88 / 102 | 83 / 104 |
| 0.02 | 0.02 / 0.00 / 0.01 | 43 / 55 / 50 | 47 / 58 |
| 0.04 | 0.00 / 0.00 / 0.00 | 29 / 34 / 30 | 30 / 35 |

(Frozen's 0.01-0.02 "missed" are runs with a chance alarm before onset, which counts as
not detecting.) One-way misses no ramp at any slope. Its delay scales like 1/s and stays
under the bound (tight at fast slopes). It is 1.2-1.6x frozen's delay, which is the price of
absorbing healthy dips. Symmetric equals one-way at fast slopes. Below s*, symmetric becomes
much slower and then misses.

## (c) False alarms of the bootstrap threshold

**Statement.** The threshold is the (1 - beta) quantile of max_t S_t over healthy streams
block-bootstrapped from the calibration cycles, with the real stream's length and task
schedule. If the healthy stream is distributed like such a bootstrap stream, then
P(any false alarm over the horizon) <= beta. Up to Monte-Carlo error this holds by
construction, because the stream's max S is exchangeable with the replicates' maxima.
The guarantee breaks in three ways:
1. **Calibration estimation error.** The bootstrap resamples the calibration sample, so its
   streams have exactly the calibration mean. A fresh healthy stream differs from that mean by
   about sigma/sqrt(n_cal). For n_cal = 300 this is 0.058 sigma = 0.29 sigma_eff, which is
   not small next to the smoothed noise.
2. **Dependence longer than a block.** Slow healthy wander that the 10-cycle blocks cannot
   reproduce.
3. **Benign upward excursions** that the calibration never saw (warm-up overshoot, a sensor
   step). For frozen and one-way they look exactly like wear. Symmetric absorbs them if they
   are slow.

**Check** (fraction of healthy streams of 1000 cycles with any alarm, beta = 0.05; "fresh"
rows average 40 calibration sets x 50 streams):

| healthy stream | frozen | oneway | symmetric |
|---|---|---|---|
| block bootstrap of the calibration sample itself | 0.05 | 0.03 | 0.05 |
| iid, fresh, n_cal = 300 | 0.22 | 0.14 | 0.15 |
| iid, fresh, n_cal = 3000 | 0.08 | 0.07 | 0.06 |
| AR(1) phi = 0.5, n_cal = 3000 | 0.12 | 0.14 | 0.13 |
| AR(1) phi = 0.98 (slow wander), n_cal = 3000 | 0.52 | 0.53 | 0.22 |
| + benign bump 0.25 sigma (1.2 sigma_eff), 200 cycles wide | 0.21 | 0.13 | 0.09 |
| + benign bump 0.5 sigma (2.5 sigma_eff) | 0.72 | 0.46 | 0.21 |
| + benign bump 1.0 sigma (5 sigma_eff) | 1.00 | 0.98 | 0.81 |
| + benign bump 2.0 sigma (10 sigma_eff) | 1.00 | 1.00 | 1.00 |

(bump rows: iid, n_cal = 3000; thresholds h*sigma_eff = 0.71 / 1.30 / 0.64 sigma.)
Reading: the beta guarantee is exact only under its own condition. In practice it is
anti-conservative by the calibration-mean error: 3-4x beta with 300 calibration cycles,
1.2-1.6x with 3000. Short-range dependence (phi = 0.5) adds a little more. That is partly the
same error, because the effective calibration size shrinks. Any unexplained benign upward
change larger than about one threshold (0.7-1.3 sigma here) is a false alarm for one-way, by
design. One-way fares slightly better than frozen on small bumps only because its threshold is
larger. Symmetric is the most robust to slow benign variation: that is exactly the property
that makes it mask wear.

## (d) Dip-then-rise ambiguity

**Statement.** Suppose the indicator dips (benign) and then rises. Without a covariate that
explains the dip, no detector can tell "recovery from the dip" from "wear starting at the
bottom of the dip" before the indicator gets back to its pre-dip level. So any rule that
detects such wear before that point raises a false alarm on every recovery with the same
probability.

**Formal argument.** Let the benign part be b_t and the wear part w_t, with x_t = b_t + w_t +
noise. Recovery: b goes down by D and comes back at slope s, w = 0. Wear: b goes down by D and
stays, w rises at slope s from the bottom. The two mean paths are identical up to tau, the time
x gets back to the pre-dip level (tau = t_rise + D/s). The noise law is the same. So the laws
of (x_1, ..., x_tau) are identical under both hypotheses. Any detector that is a function of x
alone gives P(alarm before tau | wear) = P(alarm before tau | recovery). Detection power before
tau equals the false-alarm probability on recoveries. Only information outside x can break
the tie. A covariate c_t (e.g. temperature) with b_t = f(c_t) known lets the detector use
x_t - f(c_t) = w_t + noise, which is 0 under recovery and a ramp under wear.

**Check** (dip of 3 sigma over cycles 200-400, rise at 0.005 sigma/cycle from cycle 600;
paths identical until cycle 1200; same noise for both scenarios):

| scenario | detector | P(alarm in [600, 1200)) | P(alarm >= 600) | median first alarm |
|---|---|---|---|---|
| recovery | frozen | 0.00 | 0.04 | 1486 |
| recovery | oneway | 1.00 | 1.00 | 768 |
| recovery | symmetric | 0.88 | 0.89 | 857 |
| recovery | oneway, dip explained by covariate | 0.02 | 0.04 | 1041 |
| wear | frozen | 0.00 | 0.99 | 1314 |
| wear | oneway | 1.00 | 1.00 | 768 |
| wear | symmetric | 0.88 | 0.96 | 864 |
| wear | oneway, dip explained by covariate | 1.00 | 1.00 | 748 |

Before cycle 1200 each x-only detector behaves the same in both scenarios, as the argument
requires. One-way catches the wear early (768) but alarms on every recovery. Frozen never
alarms on recovery but sees the wear only after the pre-dip level plus a threshold (1314).
With the dip explained by a covariate, one-way keeps the early detection (748) at the nominal
false-alarm rate on recoveries (0.04). For OWA on ME-AD (no temperature channel) this means a
benign dip followed by a recovery is an expected false alarm, not a bug.

## Summary

| property | symmetric (memory L) | one-way | frozen |
|---|---|---|---|
| visible drift of a ramp | capped at s*L | grows like s*t | grows like s*t |
| masking boundary | s* = h*sigma_eff/L (certain detection above; noise-assisted down to about s*/3 over 2000 cycles) | none | none |
| delay | about lag + transient above s*; long or infinite below | about lag + (h_ow*sigma_eff - Delta)/s | about lag + h*sigma_eff/s |
| absorbs benign dips / downward shifts | yes | yes | no (but they cannot alarm) |
| absorbs benign upward changes | yes, if slow | no (false alarm) | no (false alarm) |
| recovery after a dip | alarm if fast | alarm (needs covariate) | no alarm |
