# Self-Updating Machine Learning Anomaly Detection for Industrial Robot Health Monitoring and the Risk of Missing Gradual Wear

Code for a research study on a simple question: **when an anomaly detector keeps updating itself while a robot is running, does it learn slow wear as "normal" and stop warning about it?**

## About the project

Industrial robots wear out over time. A common example is a joint gearbox that slowly loses lubricant and wears, so the motor has to push harder until the joint fails. Anomaly detectors learn what a healthy robot looks like and raise an alarm when new recordings look different.

Robots in factories often switch tasks, and each switch can look "unusual" to a detector. To avoid false alarms, recent detectors keep updating themselves during use, through test-time adaptation or alarm thresholds that adjust on their own. These methods reduce false alarms, but they may also absorb a fault that develops slowly, so the alarm comes late or never. Several papers name this risk, but none has measured it on real robot wear. The ME-AD dataset, released in 2026, makes this testable for the first time.

This study:

1. **Measures the risk.** It compares detectors that never update with detectors that do, on real gradual gearbox wear (ME-AD).
2. **Checks how speed matters.** It adds slow drifts of known speed to healthy robot data (voraus-AD) to see how quickly wear must grow before an updating detector misses it.
3. **Checks the other side.** It tests whether updating still helps where it should, on robot data with harmless condition changes and no fault (NIST UR5).
4. **Tests published methods.** It runs five recent methods (CANDI, M2N2, W1-ACAS, MVT-Flow and MOMENT) under the same protocol.
5. **Proposes a safeguard.** The **anchor guard** keeps frozen reference copies of the detector for each task and raises an alarm when their scores climb steadily over many cycles. It uses CUSUM and Mann–Kendall trend tests for this.

Results are reported as detection delay, missed detections, false alarms per 1,000 cycles, AUROC and AUPRC, over 5 random seeds with 95% confidence intervals.

> Work in progress. Results and the full reproduction guide will be added with the paper.

## Layout

```
src/fmask/          library: data loaders, detectors, updating strategies, anchor guard, metrics
methods/<name>/     adaptations of published methods (CANDI, M2N2, W1-ACAS, MVT-Flow, MOMENT)
scripts/            entry points (streaming runs, experiments, metrics, figures)
tests/              unit tests (pytest)
notes/              experiment protocols and run notes
SPEC.md             shared data and output formats
COLLABORATION.md    how the work is split and how to contribute
```

## Setup

Python 3.11. Install PyTorch for your platform (https://pytorch.org), then:

```
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```

The datasets are public and are not stored here. Set `FMASK_DATA` to the folder that contains `me_ad/`, `voraus_ad/` and `nist/`.

| Dataset | What it is used for | Source |
|---|---|---|
| ME-AD (Progressive Robotics Anomaly Detection Dataset) | real gradual gearbox wear | https://zenodo.org/records/20817531 |
| voraus-AD | healthy data with added drifts of known speed | https://github.com/vorausrobotik/voraus-ad-dataset |
| NIST UR5 degradation data | harmless condition changes, no fault | https://doi.org/10.18434/M31962 |

## Reproducing the results

All runs use seeds 0–4. Every runner is resumable: it skips finished jobs, so you can stop and restart it. `clear-locks` removes stale locks after a crash. Choose the device with `FMASK_DEVICE=cuda` or `FMASK_DEVICE=cpu`.

**1. Build the ME-AD cache.** This needs about 4 GB. It reads the raw CSVs only; no pickle files are loaded.

```
python -c "from fmask.data.me_ad import build_cache; build_cache()"
```

The cache goes to `FMASK_MEAD_CACHE`, which defaults to `cache/me_ad` next to the data folder.

**2. E1: real gearbox wear (ME-AD).**

```
python scripts/run_e1.py plan
python scripts/run_e1.py run        # start once per worker; 2 workers fit a 6 GB GPU
python scripts/run_e1.py metrics
python scripts/run_e1.py report
```

Use `--streams f1` for the family-1 stream alone. Use `--strategies guard_v2 --out E1_guardv2` for the guard variant.

**3. E2: drift speed (voraus-AD).**

```
python scripts/run_e2.py plan && python scripts/run_e2.py run && python scripts/run_e2.py metrics && python scripts/run_e2.py report
```

**4. E3: harmless condition changes (NIST UR5).**

```
python scripts/run_e3.py plan --set nist && python scripts/run_e3.py run --set nist && python scripts/run_e3.py metrics --set nist && python scripts/run_e3.py report --set nist
```

Repeat with `--set nist_notemp` to leave out the joint-temperature channels.

**5. Figures and tables.**

```
python scripts/make_figures.py          # writes paper/figures and paper/tables
python scripts/make_figures.py --check  # recomputes every number and compares it with the summaries
```

Approximate times on a laptop (Intel Core i5-13420H, RTX 4050 6 GB):

| Experiment | Time |
|---|---|
| E1 | about 6 h on CPU, faster on GPU |
| E2 | about 75 min on 4 CPU workers |
| E3 | about 3 min on GPU |

Results and their write-ups are in `notes/e1_results.md`, `notes/e2_results.md`, `notes/e3_results.md` and `notes/guard_v2_results.md`.

## Licence notes

The CANDI adaptation in `methods/candi/` follows the original authors' non-commercial licence (see `methods/candi/LICENSE_CANDI`).
