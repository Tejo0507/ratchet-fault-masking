# E19 results: RATCHET-2X localises the worn joint and labels the wear local or global

Protocol: `notes/localisation_protocol.md` (9187422), fixed before the runs. Evaluation: `scripts/e19_eval.py` → `results/metrics/E19_attribution_*.csv`. In every run, E19's alarms are identical to E16's (asserted), so attribution adds information without changing detection.

## Hypotheses (first alarm after onset)

| | hypothesis | result | chance level | verdict |
|---|---|---|---|---|
| L1 | the worn joint is named, local wear | **60/60** | 10/60 | **holds** |
| L2 | a peer column fires for local wear | **56/60** | - | **holds** |
| L3 | a raw column fires for global ramps | **79/80** | - | **holds** |
| L4 | joint 3 is named for the real ME-AD gearbox fault | **f1 5/5, f2 5/5** | 1/6 per seed | **holds** |

The local-wear confusion matrix is perfectly diagonal: each worn joint 1-6 is named in 10/10 streams.

**The real fault (joint-3 gearbox).**

- Family 1 names joint 3 through its **peer** column in 5/5 seeds, so it reads the fault as local.
- Family 2 names joint 3 through the raw column in 4/5 seeds and the peer column in 1/5.

**Base rate (is joint 3 simply where alarms happen?).** No.

- Family 1: of 756 healthy-period false alarms, only 4% name joint 3, and 70% name joint 5.
- Family 2: of 115, only 4% name joint 3.

At the fault the attribution switches to joint 3 in 10/10 seeds, so it is driven by the fault, not by a noisy joint.

## Reading

- **Location and kind.** RATCHET-2X says *which joint* is wearing and *whether the wear is local or robot-wide*. This comes from the same alarm and costs nothing extra; detection is unchanged. A frozen or self-updating score monitor gives one scalar and cannot do this. On the two real gearbox faults it named the correct joint every time.
- **A by-product.** Family 1's false alarms concentrate on joint 5 (70%). The same attribution therefore points maintenance at the noisy indicator.
- **Limitations.** The global ramps in E19 put equal wear on every joint, so the local/global label is tested only at the two extremes (one joint against all joints). Wear on 2-3 joints was not tested. On family 2 the real fault was labelled "global" (raw column) in 4/5 seeds even though it is a single gearbox. That is consistent with a fault whose effect spreads into the other joints' indicators, but it shows the label is a hint, not a diagnosis.
