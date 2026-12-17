# Reproducing the paper

Every result in the paper can be rebuilt from this repository and the public datasets. This guide covers the setup, the masking study (E1 to E3) and each RATCHET experiment (E4 to E36).

## Setup

1. Install the package as in the [README](../README.md#quick-start) and download the datasets into `data/` (or set `FMASK_DATA`).
2. Build the ME-AD cache once: `python -m fmask.data.me_ad build`.
3. Choose the device with `FMASK_DEVICE=cuda` or `FMASK_DEVICE=cpu`. Every run is seeded (seeds 0 to 4), so the same device gives the same numbers.

Runs write score CSVs to `results/csv/<experiment>/` in the format of [`data_format.md`](data_format.md). The evaluation scripts read these CSVs and print or write the numbers reported in each results note. The shell scripts in `runners/` use `python` from your `PATH` (override with `PYTHON=...`) and write logs under `logs/` (override with `LOG_DIR=...`).

## Masking study

| Exp. | Question | Data | Run | Results note |
|---|---|---|---|---|
| E1 | do self-updating detectors mask real gearbox wear? | ME-AD | `python scripts/run_e1.py plan`, then `run`, `metrics`, `report` | [`e1_results.md`](../notes/e1_results.md) |
| E1, outside methods | the same question for CANDI, M2N2, W1-ACAS, MVT-Flow and MOMENT | ME-AD family 1 | `python methods/<method>/run_<method>.py --dataset me_ad ...` (see each method's README) | `notes/<method>_e1_results.md` |
| E2, E2L | how does detection delay depend on wear speed? | voraus-AD, synthetic ramps | `python scripts/run_e2.py plan`, then `run`, `metrics`, `report` | [`e2_results.md`](../notes/e2_results.md), [`e2l_results.md`](../notes/e2l_results.md) |
| E3 | false alarms under harmless changes | NIST UR5 | `python scripts/run_e3.py plan --set nist`, then `run`, `metrics`, `report` with the same `--set` | [`e3_results.md`](../notes/e3_results.md) |
| Boundary | which slow wear will an update rule miss? | voraus-AD, IMS bearings | `python scripts/masking_boundary.py`, `python scripts/bearing_test.py` | [`masking_boundary.md`](../notes/masking_boundary.md), [`bearing_results.md`](../notes/bearing_results.md) |
| Suppression | do updated detectors lower the score itself? | all datasets | `python scripts/score_suppression.py` | [`score_suppression.md`](../notes/score_suppression.md) |
| Labels | are the wear labels sensible? | ME-AD | `python scripts/label_sensitivity.py`, `python scripts/torque_labels_figure.py` | [`label_sensitivity.md`](../notes/label_sensitivity.md), [`torque_labels.md`](../notes/torque_labels.md) |

E1 takes about 6 hours on a laptop CPU (less on a GPU), E2 about 75 minutes on 4 CPU workers and E3 about 3 minutes. The runners can be stopped and restarted. They skip finished jobs, and `clear-locks` removes stale locks after a crash.

## RATCHET experiments

The RATCHET runs use `scripts/run_owa.py` (wear indicators) and `scripts/run_score_owa.py` (detector scores). Each experiment has a protocol note, written and committed before its runs, and a results note. The first lines of every results note give the exact command, runner and evaluation script. Table S1 of the Supplementary Material gives the commit of each protocol and its results.

| Exp. | Question | Runner | Evaluation | Notes |
|---|---|---|---|---|
| E2F, E2LF | friction ramps at short and long horizon (exploratory) | `scripts/run_owa_voraus.py` | `scripts/e2lf_combined.py` | [`e2f_results`](../notes/e2f_results.md), [`e2lf_results`](../notes/e2lf_results.md) |
| E4, E5CS | real lubricant leak | `scripts/run_e4.py` | `scripts/e4_analysis.py`, `scripts/e5cs_eval.py` | [`kuka_protocol`](../notes/kuka_protocol.md), [`kuka_results`](../notes/kuka_results.md), [`coxstuart_results`](../notes/coxstuart_results.md) |
| E4T | temperature as covariate | `scripts/run_owa.py --dataset kuka --no-filter --temp-covariate` | `scripts/e4t_eval.py` | [`kuka_temp_results`](../notes/kuka_temp_results.md) |
| E6S | RATCHET on detector scores | `scripts/run_score_owa.py` | `scripts/score_owa_eval.py` | [`score_owa_results`](../notes/score_owa_results.md) |
| E2LFR, E7R | masking boundary and delay; harmless dip, then wear | `runners/run_replicated.sh` | `scripts/replicated_eval.py` | [`replicated_results`](../notes/replicated_results.md) |
| E7 | harmless dip, then wear (RATCHET-S, RATCHET-D) | `scripts/run_owa.py` | `scripts/ratchet_s_eval.py`, `scripts/ratchet_d_eval.py` | [`ratchet_s_results`](../notes/ratchet_s_results.md), [`ratchet_d_results`](../notes/ratchet_d_results.md) |
| E8 | harmless excursion, then wear | `runners/run_e8.sh` | `scripts/e8_eval.py` | [`e8_results`](../notes/e8_results.md) |
| E8S | excursion in real scores | `scripts/run_score_owa.py` | `scripts/e8s_eval.py` | [`e8s_results`](../notes/e8s_results.md) |
| E9, E10 | smoothing span and false-alarm level | `runners/run_e9.sh`, `runners/run_e10.sh` | `scripts/e9_eval.py`, `scripts/e10_eval.py` | [`e9_span_results`](../notes/e9_span_results.md), [`e10_beta_results`](../notes/e10_beta_results.md) |
| E11 | equal false-alarm rates | `scripts/run_matched_fa.py` | `scripts/e11_eval.py` | [`matched_fa_results`](../notes/matched_fa_results.md) |
| E12 | peer reference (RATCHET-P) | `runners/run_e12.sh` | `scripts/e12_eval.py` | [`ratchet_p_results`](../notes/ratchet_p_results.md) |
| E13 | second real stream | `scripts/run_owa.py --dataset me_ad_f2` | `scripts/e13_eval.py` | [`family2_results`](../notes/family2_results.md) |
| E14 | multi-scale reference (RATCHET-2) | `runners/run_e14.sh` | `scripts/e14_eval.py` | [`ratchet2_results`](../notes/ratchet2_results.md) |
| E15 | estimation-aware calibration (RATCHET-2E) | `runners/run_e15.sh` | `scripts/e15_eval.py` | [`ratchet2e_results`](../notes/ratchet2e_results.md) |
| E16 | joint signals and peer contrasts together (RATCHET-2X) | `runners/run_e16.sh` | `scripts/e16_eval.py` | [`ratchet2x_results`](../notes/ratchet2x_results.md) |
| E17 | equal false-alarm rates on ME-AD friction | `scripts/run_owa.py` | `scripts/e17_eval.py` | [`matched_fa_physics_results`](../notes/matched_fa_physics_results.md) |
| E18 | pooled calibration | `scripts/e18_select_calib.py` | the same script | [`pooled_calib_results`](../notes/pooled_calib_results.md) |
| E19 | localisation | `runners/run_e19.sh` | `scripts/e19_eval.py` | [`localisation_results`](../notes/localisation_results.md) |
| E20 | wear on two or three joints | `runners/run_e20.sh` | `scripts/e20_eval.py` | [`partial_wear_results`](../notes/partial_wear_results.md) |
| E21 | span sets | `runners/run_e21.sh` | `scripts/e21_eval.py` | [`spans_results`](../notes/spans_results.md) |
| E22 | alarm tiers and runtime | `scripts/run_owa.py`, `scripts/runtime_bench.py` | `scripts/e22_eval.py` | [`two_tier_results`](../notes/two_tier_results.md) |
| E23, E25 | wear-rate estimate at the alarm | `scripts/run_owa.py` | `scripts/e23_eval.py`, `scripts/e25_select_rate.py` | [`wear_rate_results`](../notes/wear_rate_results.md), [`wear_rate2_results`](../notes/wear_rate2_results.md) |
| E24 | harmless changes on NIST | `scripts/run_owa.py --dataset nist` | counts in `scripts/final_numbers.py` | [`nist_ratchet2x_results`](../notes/nist_ratchet2x_results.md) |
| E26 to E28, E32 | floored reference | `runners/run_e26.sh`, `runners/run_e32.sh` | `scripts/e26_eval.py`, `scripts/e27_eval.py`, `scripts/e28_eval.py`, `scripts/e32_eval.py` | [`floored_ratchet_results`](../notes/floored_ratchet_results.md), [`matched_fa_floor_results`](../notes/matched_fa_floor_results.md), [`floor_scores_results`](../notes/floor_scores_results.md), [`shewhart_floor_results`](../notes/shewhart_floor_results.md) |
| E29 | full re-arm (the final RATCHET-2X) | `runners/run_e29.sh` | `scripts/e29_eval.py` | [`full_rearm_results`](../notes/full_rearm_results.md) |
| E30 | plain ramps on 20 fresh streams | `runners/run_e30.sh` | `scripts/e30_eval.py` | [`ramp_crossover_results`](../notes/ramp_crossover_results.md) |
| E31 | every operating point | `scripts/run_score_owa.py` | `scripts/e31_eval.py` | [`operating_curve_results`](../notes/operating_curve_results.md) |
| E33, E34 | CUSUM on fresh streams, stronger settings | `scripts/run_owa.py --modes cusum` | `scripts/e33_eval.py`, `scripts/e34_eval.py` | [`e33_cusum_results`](../notes/e33_cusum_results.md), [`e34_e36_results`](../notes/e34_e36_results.md) |
| E35 | RATCHET-P at equal false-alarm rates | `scripts/run_owa.py` | `scripts/e35_eval.py` | [`e34_e36_results`](../notes/e34_e36_results.md) |
| E36 | false alarms beyond the horizon | `scripts/run_owa.py` | `scripts/e36_eval.py` | [`e34_e36_results`](../notes/e34_e36_results.md) |
| Final | final numbers with the final detector | `runners/run_fin.sh` | `scripts/final_numbers.py`, `scripts/final_numbers_all.py` | [`final_numbers`](../notes/final_numbers.md), [`final_numbers_all`](../notes/final_numbers_all.md) |

## Figures and tables

```bash
python scripts/make_ratchet_figures.py   # main-text figures, written to paper/figures/
python scripts/torque_labels_figure.py   # Supplementary Figure S1
python scripts/make_figures.py --check   # earlier masking-study figures; --check recomputes every number
```

## Manuscript

`python scripts/build_paper.py` builds the manuscript and the Supplementary Material with `pdflatex` and `bibtex`. Set `TEX_BIN` if `pdflatex` is not on your `PATH`.
