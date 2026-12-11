import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fmask.strategies.adaptive import AdaBNRecalStrategy, FinetuneRecalStrategy
from fmask.stream import detector_factory

REPO = Path(__file__).resolve().parents[1]


class _CountingDet:
    name = "toy"

    def __init__(self):
        self.offset = 0.0
        self.seen_calib = 0

    def supports(self, mode):
        return True

    def fit(self, train, seed=0):
        pass

    def score(self, cycles):
        return np.array([c + self.offset for c in cycles], float)

    def partial_update(self, cycles, mode):
        self.offset -= 1.0


class _ToyRecal(FinetuneRecalStrategy):
    pass


def test_recal_threshold_uses_calib_only_and_tracks_updates():
    calib = list(np.linspace(0, 1, 101))
    s = _ToyRecal(lambda needs_adapter=False: _CountingDet(), update_every=5, window=10)
    s.fit([0.0] * 10, calib, seed=0)
    t0 = s.threshold
    assert np.isclose(t0, np.percentile(calib, 99))
    stream = [0.5] * 23
    scores, alarms = s.run(stream)
    assert len(s.thresholds) == 5
    assert np.allclose(np.diff(s.thresholds), -1.0)
    assert scores[-1] < scores[0] and alarms.sum() == 0
    assert np.isclose(s.thresholds[0], t0)


def test_recal_strategies_run_on_real_detectors(synth_data, small_ae_kwargs):
    stream = synth_data.stream[:60]
    for cls in (FinetuneRecalStrategy, AdaBNRecalStrategy):
        s = cls(detector_factory("ae", synth_data, **small_ae_kwargs))
        s.fit(synth_data.train, synth_data.calib, seed=0)
        sc, al = s.run(stream)
        assert sc.shape == (60,) and set(np.unique(al)) <= {0, 1}
        assert len(s.thresholds) >= 2 and np.all(np.isfinite(s.thresholds))
    s = FinetuneRecalStrategy(detector_factory("iforest", synth_data))
    s.fit(synth_data.train, synth_data.calib, seed=0)
    sc, al = s.run(stream)
    assert sc.shape == (60,)


def _cm():
    spec = importlib.util.spec_from_file_location("cm_e1", REPO / "scripts" / "compute_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["cm_e1"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_compute_metrics_ref_and_slow_flags(tmp_path):
    n = 300
    order = np.arange(n)
    tk = order / n
    label = np.where(tk < 0.5, -1, np.where(tk < 0.8, 0, np.where(tk < 0.95, -1, 1)))
    exp = tmp_path / "csv" / "EXP"
    exp.mkdir(parents=True)
    pd.DataFrame(dict(cycle_id=order, task_id=0, label=label, order=order, time_key=tk)).to_csv(
        exp / "labels.csv", index=False)
    rng = np.random.default_rng(0)
    for st, slope in (("frozen", 10.0), ("finetune", 2.0)):
        sc = rng.normal(0, 1, n) + slope * np.clip(tk - 0.8, 0, None) / 0.2
        pd.DataFrame(dict(method="core", detector="ae", strategy=st, seed=0, cycle_id=order, task_id=0,
                          score=sc, alarm=(sc > 2.5).astype(int))).to_csv(
            exp / f"core__ae__{st}__seed0.csv", index=False)
    cm = _cm()
    assert cm.main(["--experiment", "EXP", "--root", str(tmp_path), "--ref", "label0",
                    "--slow-time", "0.80", "1.01"]) == 0
    pr = pd.read_csv(tmp_path / "metrics" / "EXP_per_run.csv").set_index("strategy")
    assert np.isfinite(pr.loc["finetune", "masking_score_slow"])
    assert pr.loc["finetune", "masking_score_slow"] > 0.4
    assert 0 <= pr.loc["frozen", "alarm_rate_slow"] <= 1
    lab = pd.read_csv(exp / "labels.csv").drop(columns="time_key")
    lab.to_csv(exp / "labels.csv", index=False)
    assert cm.main(["--experiment", "EXP", "--root", str(tmp_path), "--slow-time", "0.8", "1.0"]) == 1
