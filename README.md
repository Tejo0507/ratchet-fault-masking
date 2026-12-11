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

## Licence notes

The CANDI adaptation in `methods/candi/` follows the original authors' non-commercial licence (see `methods/candi/LICENSE_CANDI`).
