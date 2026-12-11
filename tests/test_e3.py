import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fmask.data.common import Cycle, data_root

REPO = Path(__file__).resolve().parents[1]


def _run_e3():
    spec = importlib.util.spec_from_file_location("run_e3", REPO / "scripts" / "run_e3.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_e3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _stream():
    out, i = [], 0
    for cond, rep, n in ((0, 3, 4), (1, 1, 3), (1, 3, 3)):
        for _ in range(n):
            out.append(Cycle(np.zeros((5, 2), np.float32), i, cond, 0, i,
                             {"condition": f"c{cond}", "rep": rep}))
            i += 1
    return out


def test_jobs_and_skips():
    m = _run_e3()
    js = m.jobs()
    assert len(js) == (8 + 6) * 5
    assert ("nist", "iforest", "adabn", 0) not in js
    assert ("nist", "iforest", "guard", 4) in js
    assert ("nist", "ae", "adabn_recal", 2) in js


def test_labels_with_meta_segments():
    m = _run_e3()
    lab = m.labels_with_meta(_stream())
    assert list(lab.columns[:4]) == ["cycle_id", "task_id", "label", "order"]
    assert lab.segment.tolist() == [0] * 4 + [1] * 3 + [2] * 3
    assert lab.in_train_condition.tolist() == [1] * 4 + [0] * 6


def test_run_metrics_counts_false_alarms():
    m = _run_e3()
    lab = m.labels_with_meta(_stream())
    alarm = [0, 0, 0, 1, 1, 1, 0, 0, 0, 1]
    run = pd.DataFrame(dict(method="core", detector="ae", strategy="frozen", seed=0,
                            cycle_id=range(10), task_id=lab.task_id, score=0.0, alarm=alarm))
    row, pc = m.run_metrics(run, lab)
    assert row["alarms"] == 4 and row["n"] == 10
    assert row["fa_per_1000"] == pytest.approx(400)
    assert row["fa_per_1000_train_cond"] == pytest.approx(250)
    assert row["fa_per_1000_shifted"] == pytest.approx(500)
    assert row["fa_per_1000_shifted_rep1"] == pytest.approx(1000 * 2 / 3)
    assert row["fa_per_1000_shifted_rep3"] == pytest.approx(1000 / 3)
    assert pc.set_index("task_id").alarm_rate.to_dict() == pytest.approx({0: 0.25, 1: 0.5})


def test_claim_is_exclusive(tmp_path):
    m = _run_e3()
    p = tmp_path / "x.csv"
    assert m._claim(p) and not m._claim(p)


def test_summarise_ci():
    m = _run_e3()
    pr = pd.DataFrame(dict(detector="ae", strategy="frozen", seed=range(5),
                           fa_per_1000=[10.0, 12, 14, 16, 18]))
    s = m.summarise(pr)
    assert s.fa_per_1000[0] == pytest.approx(14) and s.fa_per_1000_ci[0] > 0


@pytest.mark.skipif(not (data_root() / "nist").exists(), reason="NIST data not available")
def test_nist_calib_stride_backward_compatible():
    from fmask.data import nist
    old = nist.load_split()
    assert len(old.calib) < 50
    new = nist.load_split(window=125, calib_stride=25)
    assert len(new.calib) >= 200
    ref = nist.load_split(window=125)
    assert len(new.stream) == len(ref.stream) and len(new.train) == len(ref.train)
    assert np.array_equal(new.stream[0].signals, ref.stream[0].signals)
    assert {c.label for c in new.stream} == {0}
