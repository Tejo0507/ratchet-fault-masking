# E34 protocol: stronger CUSUM baselines against RATCHET-2X

Fixed on 17 Dec 2026, before any E34 run. This file is committed first.

## Why

E33 compared RATCHET-2X with one CUSUM setting: allowance k = 0.5 on the six standardised raw indicators. The internal review asked whether CUSUM was set up to lose. Two changes could make it stronger: monitoring the same 12 columns as RATCHET-2X (six raw indicators and six peer contrasts), and a smaller allowance, which suits slow drifts. E34 runs both, alone and together, on the same streams as E33.

## Variants

| name | columns | k | output |
|---|---|---|---|
| CUSUM-12 | raw + peer (`--augment`) | 0.5 | `E34_cusum12` |
| CUSUM-k0.25 | raw | 0.25 (`--cusum-k 0.25`) | `E34_cusumk025` |
| CUSUM-12-k0.25 | raw + peer | 0.25 | `E34_cusum12k025` |

Every variant takes its threshold from the same moving-block bootstrap at the same family-wise level beta = 0.05 as every other monitor. The option `--cusum-k` (default 0.5) is added to `run_owa_voraus.py` and `run_owa.py` for this experiment and leaves every earlier run unchanged.

## Runs

- **Synthetic.** `run_owa_voraus.py --horizon 1200 --slopes 0.002 0.0005 0.0002 0.0001`, both conditions, stream seeds 10-29 (`--seeds k --stream-seed k`), `--modes cusum`, the variant's options, output `<name>/seed<k>`.
- **Real data.** `run_owa.py --dataset <d> --modes cusum --seeds 0 1 2 3 4`, the variant's options, for ME-AD family 1, ME-AD family 2, KUKA and NIST, output `<name>_<d>`.
- **Comparison.** RATCHET-2X with full re-arm: `E30_Xra` on the synthetic streams, paired by (stream seed, condition, slope), and its stored real-data runs. A missed run counts as an infinite delay.
- **Evaluation.** `scripts/e34_eval.py`. No setting is tuned after the runs.

## Hypotheses (per variant)

- **C1 (no masking).** The variant detects all 160 synthetic wear runs. Reported.
- **C2 (with task changes).** Over the 80 paired runs with task changes, RATCHET-2X's delay is below the variant's (paired one-sided Wilcoxon p < 0.05), and its median delay is lower at each of the four slopes.
- **C3 (no task changes).** The median paired ratio RATCHET-2X/variant over the 80 runs without task changes is at most 1.1.
- **C4 (real data, reported).** False alarms per 1000 healthy cycles on the four real datasets, and detection and delay of the real faults, against RATCHET-2X.

## How the result is used

- All variants and outcomes go into the Supplementary Material with the per-cell table, and the CUSUM sentence of the Results covers them.
- If C3 fails for a variant, the paper states that this CUSUM is faster than RATCHET-2X on stable ramps, with the measured size.
- If C2 fails for a variant, the claim that RATCHET-2X beats CUSUM with task changes is limited to the variants for which C2 held.
- If a variant raises more false alarms on real data than RATCHET-2X, that is reported next to its delays.
