import importlib.util
import sys
from pathlib import Path

import numpy as np

from fmask.data.common import Cycle

REPO = Path(__file__).resolve().parents[1]


def _run_e2():
    spec = importlib.util.spec_from_file_location("run_e2", REPO / "scripts" / "run_e2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_e2"] = mod
    spec.loader.exec_module(mod)
    return mod


class _Data:

    def __init__(self, train, stream):
        self.train, self.stream, self.effort_idx = train, stream, [1]

    def with_stream(self, stream, **info):
        return _Data(self.train, stream)


def _cycles(n, rng):
    return [Cycle(rng.normal(size=(20, 2)).astype(np.float32), i, 0, 0, i, {}) for i in range(n)]


def test_set_name_roundtrip_and_jobs():
    m = _run_e2()
    assert m.parse_set(m.set_name("tasks", 0.002)) == ("tasks", 0.002)
    js = m.jobs(["tasks"], [0.01], ["ae", "iforest"], m.MAIN + m.ABLATIONS, [0])
    assert ("tasks_s0.01", "iforest", "adabn", 0) not in js
    assert ("tasks_s0.01", "iforest", "guard_nomk", 0) not in js
    assert ("tasks_s0.01", "ae", "guard_nomk", 0) in js
    assert len(js) == 13 + 6


def test_make_stream_ramp_labels_and_tasks():
    m = _run_e2()
    rng = np.random.default_rng(0)
    base = _Data(_cycles(50, rng), _cycles(200, rng))
    d = m.make_stream(base, "tasks", 0.01, onset=120)
    lab = np.array([c.label for c in d.stream])
    assert (lab[:120] == 0).all() and (lab[120:] == 1).all()
    drift = np.array([c.meta.get("drift", 0.0) for c in d.stream])
    assert np.isclose(drift[130], 0.1)
    assert {c.task_id for c in d.stream[:120]} == {0, 1, 2}
    n = m.make_stream(base, "notask", 0.01, onset=120)
    assert {c.task_id for c in n.stream} == {0}
    np.testing.assert_allclose(n.stream[150].signals[:, 0], base.stream[150].signals[:, 0])
