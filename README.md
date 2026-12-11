# Fault masking in self-updating anomaly detectors for industrial robots

This repository holds the code for a study of **fault masking**: when an anomaly detector keeps updating itself while a robot runs (test-time adaptation, or a self-adjusting alarm threshold), it may learn a slowly developing fault, such as gearbox wear, as "normal" and never raise the alarm.

The code compares detectors that never update with detectors that do, on real gradual gearbox wear (ME-AD dataset), on healthy robot data with added slow drifts of known speed (voraus-AD dataset), and on robot data with harmless condition changes and no fault (NIST UR5 dataset). It also contains a proposed safeguard, the **anchor guard**, which keeps frozen reference copies of the detector and raises an alarm when their scores climb steadily over many cycles.

> Work in progress. Results and the full reproduction guide will be added with the paper.

## Layout

```
src/fmask/          library: data loaders, detectors, updating strategies, anchor guard, metrics
methods/<name>/     adaptations of published methods (CANDI, M2N2, W1-ACAS, MVT-Flow, MOMENT)
scripts/            entry points (streaming runs, metrics, figures)
tests/              unit tests (pytest)
SPEC.md             shared data and output formats
```

## Setup

Python 3.11. Install PyTorch for your platform (https://pytorch.org), then:

```
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```

The datasets are public and are not stored here. Set `FMASK_DATA` to the folder that contains `me_ad/`, `voraus_ad/` and `nist/`.

| Dataset | Source |
|---|---|
| ME-AD (Progressive Robotics Anomaly Detection Dataset) | https://zenodo.org/records/20817531 |
| voraus-AD | https://github.com/vorausrobotik/voraus-ad-dataset |
| NIST UR5 degradation data | https://doi.org/10.18434/M31962 |
