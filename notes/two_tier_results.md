# E22 results: two-tier RATCHET-2X alarms, plus runtime

Protocol: `notes/two_tier_protocol.md`, committed before the runs. Evaluation: `scripts/e22_eval.py`.

## Two tiers from one monitor

- **Tier 1 (joint alarm):** the alarm's attributed column is a peer column.
- **Tier 2 (robot-wide alarm):** the attributed column is a raw column.

There is no new parameter, and detection is unchanged.

| | result | verdict |
|---|---|---|
| K1 harmless whole-robot dip and return: any Tier-1 alarm | **0/10** (any alarm: 10/10) | **holds** |
| K2 local wear: Tier-1 alarm after onset | **60/60** | **holds** |
| K3 global ramps: Tier-2 alarm after onset | **80/80** | **holds** |
| K4 real joint-3 gearbox fault: Tier-1 alarm naming joint 3 | **f1 5/5, f2 5/5** | **holds** |

Slope 0 (healthy, 20 streams): 2/20 streams alarm, both Tier 1, as in E16.

## Reading

- **The harmless-change limitation becomes a feature.** Proposition 4 says no signal-only monitor can tell a harmless robot-wide change from robot-wide wear. RATCHET-2X does not pretend to. It routes such changes to Tier 2 ("robot-wide change; check temperature, payload, maintenance"), while Tier 1 stays silent on them (0/10, better than RATCHET-2P's 2/10). Tier 1 still catches every local-wear run and both real gearbox faults, naming joint 3. An operator who acts only on Tier 1 gets RATCHET-2P's immunity to harmless changes, and Tier 2 is still there for robot-wide wear.
- **ME-AD false alarms by tier.** In the healthy periods, 614 alarms were Tier 1 and 257 Tier 2 (all 10 seeds). Most f1 Tier-1 false alarms point to joint 5 (E19), so the tiers do not cut false alarms on that stream. They change the meaning of an alarm, not the false-alarm rate.

## Runtime (`scripts/runtime_bench.py`, real ME-AD f1, one CPU core, pure Python)

- **Stream:** 15,580 cycles × 12 columns (6 joints + 6 peer contrasts), 8 tasks.
- **Monitoring: 50 µs per cycle**, about 4 orders of magnitude below the cycle time of a robot task.
- **Calibration:** 56 s one-off (B = 200 bootstrap streams).
- **Peer transform:** 0.03 s for the whole stream.
- **State:** 48 floats per task.
