import numpy as np

from fmask.data.common import Cycle
from fmask.data.voraus import extend_stream
from fmask.strategies import STRATEGIES, make_strategy
from fmask.strategies.adaptive import FinetuneRecalStrategy
from fmask.strategies.guard import GuardStrategy
from fmask.strategies.two_level import TwoLevelStrategy, combine
from fmask.stream import detector_factory


def test_registered():
    assert STRATEGIES["two_level"] is TwoLevelStrategy


def test_combine_guard_alone_and_confirmation():
    a1 = np.array([1, 0, 1, 0, 0, 1, 0])
    S = np.array([0.0, 0.0, 1.0, 3.0, 12.0, 0.0, 2.5])
    a2 = np.array([0, 0, 0, 0, 1, 0, 0])
    score, alarm = combine(a1, S, a2, h_c=2.0, w=1, h=10.0)
    np.testing.assert_array_equal(alarm, [0, 0, 0, 0, 1, 0, 0])
    _, alarm_w = combine(a1, S, a2, h_c=2.0, w=2, h=10.0)
    np.testing.assert_array_equal(alarm_w, [0, 0, 0, 1, 1, 0, 1])
    assert score[3] == 3.0 and score[4] == 12.0


def test_combine_never_alarms_less_than_guard_and_is_causal():
    rng = np.random.default_rng(0)
    a1 = (rng.random(300) < 0.3).astype(int)
    S = np.abs(rng.normal(0, 3, 300))
    a2 = (rng.random(300) < 0.02).astype(int)
    _, al = combine(a1, S, a2, 2.0, 5)
    assert (al >= a2).all()
    a1b, Sb = a1.copy(), S.copy()
    a1b[200:], Sb[200:] = 1, 100.0
    _, alb = combine(a1b, Sb, a2, 2.0, 5)
    np.testing.assert_array_equal(al[:200], alb[:200])


def test_matches_offline_combination_of_standalone_strategies(synth_data, small_ae_kwargs):
    from fmask.stream import prepare
    data = prepare(synth_data, ramp_slope=0.02, ramp_onset=150)
    fac = detector_factory("ae", data, **small_ae_kwargs)
    tl = make_strategy("two_level", fac).fit(data.train, data.calib, seed=0)
    s, a = tl.run(data.stream)
    assert len(s) == len(a) == len(data.stream) and set(np.unique(a)) <= {0, 1}
    _, a1 = FinetuneRecalStrategy(fac).fit(data.train, data.calib, seed=0).run(data.stream)
    s2, a2 = GuardStrategy(fac).fit(data.train, data.calib, seed=0).run(data.stream)
    np.testing.assert_allclose(tl.guard_scores, s2, atol=1e-6)
    _, ref = combine(a1, s2, a2, tl.h_c, tl.w)
    assert (a == ref).mean() > 0.98
    assert a[150:].sum() >= 1


def _cyc(n):
    return [Cycle(np.full((5, 2), i, np.float32), 10 + i, 0, 0, i, {}) for i in range(n)]


def test_extend_stream_keeps_originals_and_is_seeded():
    base = _cyc(30)
    out = extend_stream(base, 100, seed=7)
    assert len(out) == 100
    assert [c.order for c in out] == list(range(100))
    ids = [c.cycle_id for c in out]
    assert ids == sorted(ids) and len(set(ids)) == 100
    for c, b in zip(out[:30], base):
        assert c.cycle_id == b.cycle_id and np.array_equal(c.signals, b.signals)
    for c in out[30:]:
        src = c.meta["resampled_from"]
        assert 10 <= src < 40 and np.array_equal(c.signals, base[src - 10].signals)
    again = extend_stream(base, 100, seed=7)
    assert [c.meta.get("resampled_from") for c in again] == [c.meta.get("resampled_from") for c in out]
    other = extend_stream(base, 100, seed=8)
    assert [c.meta.get("resampled_from") for c in other] != [c.meta.get("resampled_from") for c in out]
    out[0].signals[:] = -1
    assert base[0].signals[0, 0] == 0
    assert len(extend_stream(base, 10)) == 30


def test_e2_make_stream_horizon():
    import importlib.util
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_e2_h", repo / "scripts" / "run_e2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["run_e2_h"] = m
    spec.loader.exec_module(m)

    class _D:
        def __init__(self, train, stream):
            self.train, self.stream, self.effort_idx = train, stream, [1]

        def with_stream(self, stream, **info):
            return _D(self.train, stream)

    rng = np.random.default_rng(0)
    cyc = [Cycle(rng.normal(size=(20, 2)).astype(np.float32), i, 0, 0, i, {}) for i in range(200)]
    d = m.make_stream(_D(cyc[:50], cyc), "tasks", 0.001, onset=120, horizon=1200)
    assert len(d.stream) == 1320
    lab = np.array([c.label for c in d.stream])
    assert (lab[:120] == 0).all() and (lab[120:] == 1).all()
    assert np.isclose(d.stream[-1].meta["drift"], 0.001 * 1199)
    assert {c.task_id for c in d.stream[1000:1120]} == {0, 1, 2}
    assert len(m.make_stream(_D(cyc[:50], cyc), "notask", 0.01, onset=120).stream) == 200
