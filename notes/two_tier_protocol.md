# E22 protocol: two-tier RATCHET-2X alarms

Fixed on 15 Dec 2026 at about 00:50, before any E22 run.

## Why

RATCHET-2X alarms on a harmless change that raises every joint (E16: 10/10 harmless returns). Proposition 4 shows that no monitor that sees only the signals can separate such a change from wear that is identical on all joints. The attribution added in E19 supports a two-tier output from the **same** monitor, with no new parameter:

- **Tier 1 (joint alarm):** an alarm whose attributed column is a peer column, meaning "joint j is wearing".
- **Tier 2 (robot-wide alarm):** an alarm whose attributed column is a raw column, meaning "the whole robot changed; check for a common cause such as temperature, payload or a maintenance action".

## Runs (RATCHET-2X, `--augment`, with attribution)

The benchmarks are reruns of E16 settings in new folders: E12_return (harmless whole-robot dip and return, 10 streams) → `E22_return`, and E2LFRZ (slope 0, 20 streams) → `E22_LFRZ`. Tier counts for wear runs come from the existing E19/E20 attribution files (local wear, partial wear, global ramps, ME-AD f1/f2).

## Hypotheses

- **K1 (Tier 1 is immune to the harmless whole-robot change).** At most 2/10 harmless-return streams raise any Tier-1 alarm. This matches RATCHET-2P's 2/10.
- **K2 (Tier 1 catches local wear).** In local-wear runs (E19, 60 runs), a Tier-1 alarm occurs after onset in ≥ 55/60.
- **K3 (Tier 2 catches robot-wide wear).** In global ramps (E19, 80 runs), a Tier-2 alarm occurs after onset in 80/80.
- **K4 (real faults reach Tier 1).** On ME-AD f1 and f2 (E19 files), a Tier-1 alarm naming joint 3 occurs in the final phase in ≥ 4/5 seeds per family.

These are reported as counts. Detection itself is unchanged: an alarm in either tier is an alarm.
