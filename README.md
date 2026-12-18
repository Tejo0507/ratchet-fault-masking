<div align="center">

# Fault masking in self-adapting anomaly detectors for industrial robots

**Measuring, predicting and preventing it, with RATCHET-2X**

[![Tests](https://github.com/Tejo0507/ratchet-fault-masking/actions/workflows/tests.yml/badge.svg)](https://github.com/Tejo0507/ratchet-fault-masking/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25341342.svg)](https://doi.org/10.5281/zenodo.25341342)
[![Paper](https://img.shields.io/badge/paper-Frontiers%20in%20Robotics%20and%20AI-lightgrey.svg)](#citation)

[Paper](#citation) · [Quick start](#quick-start) · [Results](#main-results) · [Reproduce](docs/REPRODUCING.md) · [Cite](#citation)

</div>

Anomaly detectors for industrial robots are often allowed to keep adapting while the robot works, because a fixed detector raises false alarms whenever the task, payload or temperature changes. Gearbox wear is much slower than these harmless changes, so a detector that keeps learning can come to accept a worn gearbox as normal. We call this **fault masking**.

This repository holds the code, experiment protocols and result notes for the paper *Self-Adapting Machine Learning Anomaly Detectors in Industrial Robots: Measuring, Predicting and Preventing Fault Masking*. It has three parts:

1. **Measure.** We run 13 self-updating detectors, including recent test-time adaptation methods, next to identical copies that never update, on a public run-to-failure recording of a robot gearbox.
2. **Predict.** A simple model of each update rule's memory says, before any new runs, which slow wear a detector will miss.
3. **Prevent.** **RATCHET-2X** is a detector whose reference can follow harmless changes downwards but never upwards, because wear can only increase friction.

<p align="center">
  <img src="paper/figures/ratchet_architecture.png" width="900" alt="RATCHET-2X pipeline: robot signals, per-joint friction indicators and peer contrasts, the one-way reference, and a calibrated alarm that names the worn joint.">
</p>

## How RATCHET-2X works

For every joint and every robot cycle, RATCHET-2X fits a friction model to the motor torque and joint speed, giving one friction value per joint that rises as the gearbox wears. It then compares each joint with the median of the other joints, so a change that affects the whole robot cancels out and wear on one joint stands out.

Each signal is checked against a **one-way reference**, the running minimum of a slow moving average:

```
r_t = min(r_{t-1}, m_t)
```

The reference follows falls in friction (warm-up, a lighter payload, a new task) but holds when friction rises. Between alarms it can absorb no more wear than the healthy signal declines, and the paper proves this bound. Fast, medium and slow smoothers run against the same reference, so both quick and slow wear are seen. The alarm threshold for every signal is set once, from healthy cycles only, by a block bootstrap of the whole monitoring loop. When an alarm fires, it says which joint raised it.

The code is in [`src/fmask/oneway.py`](src/fmask/oneway.py).

## Main results

<p align="center">
  <img src="paper/figures/ratchet_masking.png" width="820" alt="For 13 detector pairs on real gearbox wear, the self-updating copy often lowers the anomaly score and flags far fewer cycles than the copy that never updates.">
</p>

**Self-updating detectors mask slow wear.**
- In 8 of the 13 pairs, updating at least halved the alarms during slow gearbox wear.
- Three fine-tuned detectors (AE, VAE and MVT-Flow) missed the final failure in every seed, while their fixed copies caught it.
- Masking also appeared during a lubricant leak on a second robot (KUKA KR16).

**Masking can be predicted.** Before new runs, the memory model of each update rule predicted which slow wear would be missed, and it was right in all 60 test groups.

**RATCHET-2X prevents it.**

| Test | Result |
|---|---|
| Masking | never masked wear in any test where it was run |
| Localisation | named the failed joint in both gearbox failures, and the worn joint in all 110 synthetic cases of local wear |
| Harmless changes (NIST UR5: payload, speed, cold start) | no false alarms |
| Same false-alarm rate as a fixed reference | both gearbox failures detected at least as early; synthetic wear detected earlier after harmless changes and when only some joints wore |
| Lubricant leak (KUKA KR16, single-scale RATCHET) | detected in every seed, 33 hours before a Cox–Stuart trend test used for gear monitoring |

**Where it helps least.** The advantage is smallest when tasks change very often. At its default threshold, RATCHET-2X raises more false alarms than a fixed reference, which is why we compare the two at equal false-alarm rates. Every experiment, including the ones where RATCHET lost, is reported in the paper and in [`notes/`](notes).

## Quick start

Python 3.11 or newer. Install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
git clone https://github.com/Tejo0507/ratchet-fault-masking.git
cd ratchet-fault-masking
pip install -r requirements.txt
pip install -e .
```

Run RATCHET-2X on a synthetic six-joint robot. The stream has a harmless drop in friction on every joint, then slow wear on joint 3:

```bash
python examples/quickstart.py
```

```
false alarms before the wear starts: 0
wear detected 269 cycles after it started
alarm raised by the peer contrast of joint 3
self-updating reference: 0 alarms before the wear, wear missed
fixed reference: 0 alarms before the wear, wear missed
```

To use RATCHET-2X on your own robot, compute one wear indicator per joint and cycle (for example with `fmask.oneway.robot_friction_indicators`), then:

```python
import numpy as np
from fmask.oneway import OneWayMonitor, PeerContrast

peers = PeerContrast().fit(h_cal, task_cal)
x_cal = np.hstack([h_cal, peers.transform(h_cal, task_cal)])
x_new = np.hstack([h_new, peers.transform(h_new, task_new)])

monitor = OneWayMonitor(mode="ratchet2", r2_rearm="all")
monitor.fit(x_cal, task_cal, horizon=len(x_new), task_stream=task_new)
score, alarm = monitor.run(x_new, task_new)
```

Here `h_cal` holds indicators from healthy cycles, with shape `(cycles, joints)`, and `task_cal` holds the task id of each cycle. After `run`, `monitor.alarm_col` gives the signal that raised each alarm.

Run the tests (about 4 minutes on a laptop CPU):

```bash
python -m pytest -q
```

## Data

The datasets are public and are not stored here. Download them into `data/` (or set `FMASK_DATA` to another folder) with this layout:

| Dataset | Robot and change | Used for | Folder | Source |
|---|---|---|---|---|
| ME-AD | Mitsubishi RV-7FM, real gearbox wear | masking study, real wear | `data/me_ad/extracted/ME-AD/CSV/` | [Zenodo](https://doi.org/10.5281/zenodo.20817531) |
| KUKA KR16 wear test | KUKA KR16, real lubricant leak | masking, real wear | `data/kuka_awt/` | [University of Sheffield](https://doi.org/10.15131/shef.data.27368490), fetched by `scripts/kuka_extract.py` |
| voraus-AD | six-axis cobot, injected friction wear | benchmarks, boundary test | `data/voraus_ad/voraus-ad-dataset-100hz.parquet` | [voraus robotik](https://github.com/vorausrobotik/voraus-ad-dataset) |
| NIST UR5 degradation | UR5, payload, speed and cold start | false alarms | `data/nist/` | [NIST](https://doi.org/10.18434/M31962) |
| IMS bearings | test rig, real bearing wear | score suppression | `data/bearing_raw/nasa_ims/extracted/` | [NASA Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/) |

The ME-AD loader reads only the raw CSV files and never loads the pickle files shipped with the dataset. Build its cache once (about 4 GB):

```bash
python -m fmask.data.me_ad build
```

## Reproducing the paper

Every number in the paper comes from scripts in this repository. [`docs/REPRODUCING.md`](docs/REPRODUCING.md) maps each experiment (E1 to E36) to its protocol, the command that runs it, the script that evaluates it and the note that reports it.

Each experiment from E4 onwards followed a protocol committed to this repository before its runs. Table S1 of the Supplementary Material lists the commit of each protocol and of its results, so anyone can check the order with `git show <commit>`.

The per-run outputs behind the tables and figures (about 4 GB of score CSVs, labels and metrics) are archived on Zenodo at [doi:10.5281/zenodo.25384580](https://doi.org/10.5281/zenodo.25384580). Unzip all of its archives into the root of this repository to recreate `results/` and rebuild the tables and figures without rerunning the experiments.

## Repository layout

```
src/fmask/             library
  oneway.py            RATCHET, RATCHET-P, RATCHET-2 and RATCHET-2X, plus CUSUM and Cox–Stuart baselines
  detectors/           autoencoder, variational autoencoder, isolation forest
  strategies/          fine-tuning, AdaBN, test-time adaptation, conformal and guard strategies
  data/                loaders for ME-AD, KUKA, voraus-AD and NIST
  stream.py            streaming runner that writes one score CSV per run
  metrics.py           detection delay, missed failures, false alarms, AUROC, AUPRC
methods/               adaptations of published methods: CANDI, M2N2, W1-ACAS, MVT-Flow, MOMENT
scripts/               experiment runners, evaluations, figures and tables
runners/               shell scripts that launch the batches of E8 to E32
notes/                 protocol and results note for every experiment
paper/                 manuscript source, figures and tables
examples/              quickstart.py
tests/                 unit tests (pytest)
docs/                  data formats and the reproduction guide
```

The score CSV format shared by every method is described in [`docs/data_format.md`](docs/data_format.md).

## Citation

If you use this code or the results, please cite:

```bibtex
@article{tejosridhar2026faultmasking,
  title   = {Self-Adapting Machine Learning Anomaly Detectors in Industrial Robots: Measuring, Predicting and Preventing Fault Masking},
  author  = {{Tejo Sridhar M V S} and {Jayavarshini D} and {CH. Lakshmi Prabhas} and {T. Grace Shalini}},
  journal = {Frontiers in Robotics and AI},
  year    = {2026},
  note    = {Submitted}
}
```

To cite the code itself, use the Zenodo archive. The DOI below always points to the latest version; each release also has its own DOI on the Zenodo page.

```bibtex
@software{tejosridhar2026code,
  title   = {Self-Adapting Machine Learning Anomaly Detectors in Industrial Robots: Measuring, Predicting and Preventing Fault Masking (code and experiment records)},
  author  = {{Tejo Sridhar M V S} and {Jayavarshini D} and {CH. Lakshmi Prabhas} and {T. Grace Shalini}},
  year    = {2026},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.25341342}
}
```

To cite the per-run results, use the Zenodo dataset:

```bibtex
@dataset{tejosridhar2026data,
  title   = {Per-run results for "Self-Adapting Machine Learning Anomaly Detectors in Industrial Robots: Measuring, Predicting and Preventing Fault Masking"},
  author  = {{Tejo Sridhar M V S} and {Jayavarshini D} and {CH. Lakshmi Prabhas} and {T. Grace Shalini}},
  year    = {2026},
  publisher = {Zenodo},
  doi     = {10.5281/zenodo.25384580}
}
```

GitHub's "Cite this repository" button gives the same information from [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The notes, figures and manuscript text are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Two folders keep the licences of their upstream code:
- [`methods/candi/`](methods/candi) follows the original CANDI licence, which allows non-commercial use only ([`LICENSE_CANDI`](methods/candi/LICENSE_CANDI)).
- [`methods/mvtflow/`](methods/mvtflow) contains a port of the voraus-AD MVT-Flow model under its MIT licence ([`LICENSE_voraus-ad_MIT.txt`](methods/mvtflow/LICENSE_voraus-ad_MIT.txt)).

## Acknowledgements

We thank the authors of ME-AD, the KUKA KR16 wear test, voraus-AD, the NIST UR5 degradation data and the IMS bearing data for releasing their recordings, and the authors of CANDI, M2N2, W1-ACAS, MVT-Flow and MOMENT for describing or releasing their methods. The UR5 and KUKA KR16 drawings in the figures are rendered from the open ROS description packages of Universal Robots (BSD-3-Clause) and ROS-Industrial (BSD).

## Contact

T. Grace Shalini (corresponding author), gracesht@srmist.edu.in. For questions about the code, please [open an issue](https://github.com/Tejo0507/ratchet-fault-masking/issues).

Department of Computational Intelligence and Department of Computing Technologies, School of Computing, SRM Institute of Science and Technology, Kattankulathur, Tamil Nadu, India.
