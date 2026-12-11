import numpy as np
import pytest

from fmask.strategies import STRATEGIES, make_strategy
from fmask.strategies.guard_v2 import EDetector, GuardV2Strategy, conformal_p, jump_e, trend_e
from fmask.stream import detector_factory


def test_registered():
    assert STRATEGIES["guard_v2"] is GuardV2Strategy


@pytest.mark.parametrize("f,arg", [(trend_e, 0.5), (trend_e, 1.0), (jump_e, 0.1)])
def test_calibrators_are_e_values(f, arg):
    p = (np.arange(200000) + 0.5) / 200000
    e = np.array([f(x, arg) for x in p])
    assert (e >= 0).all()
    assert e.mean() <= 1.0 + 1e-3


def test_conformal_p_uniform_under_exchangeability():
    rng = np.random.default_rng(0)
    m = rng.normal(size=4000)
    p = GuardV2Strategy.pvalues_from_signal(m, np.zeros(4000, bool), [0] * 4000, Kb=20)
    p = p[~np.isnan(p)]
    assert len(p) == 4000 - 20
    assert abs(p.mean() - 0.5) < 0.02
    assert abs((p < 0.1).mean() - 0.1) < 0.02


def test_conformal_p_extreme_and_ties():
    assert conformal_p([0.0, 1.0, 2.0, 5.0], 5.0, 0.0) == 0.0
    assert conformal_p([0.0, 1.0, 2.0, 5.0], 5.0, 1.0) == 0.25
    assert conformal_p([0.0, 1.0, 2.0, 5.0], 0.0, 1.0) == 1.0
    assert conformal_p([1.0, 1.0, 1.0], 1.0, 0.5) == 0.5


def test_edetector_false_alarm_rate_under_null():
    rng = np.random.default_rng(3)
    p = rng.random(50000)
    _, alarm = GuardV2Strategy.edetect(p, [0] * len(p), (0.5,), (0.1,), 100.0)
    assert 1000 * alarm.mean() <= 10.0


def test_edetector_resets_and_detects_shift():
    d = EDetector((0.5,), (0.1,), 100.0)
    alarms = [d.update(0.01)[1] for _ in range(50)]
    assert any(alarms)
    first = alarms.index(True)
    assert (d.R == 0).all() or first < 49


def test_pooling_across_tasks_is_faster():
    rng = np.random.default_rng(0)
    n, tasks = 3000, [t % 4 for t in range(3000)]
    m = rng.normal(size=n)
    m[2000:] += 1.0
    p = GuardV2Strategy.pvalues_from_signal(m, np.zeros(n, bool), tasks, Kb=20)
    _, a_pool = GuardV2Strategy.edetect(p, tasks, (0.5,), (0.1,), 1000.0, pool=True)
    _, a_task = GuardV2Strategy.edetect(p, tasks, (0.5,), (0.1,), 1000.0, pool=False)
    d_pool = np.flatnonzero(a_pool[2000:])[0]
    d_task = np.flatnonzero(a_task[2000:])[0]
    assert d_pool < d_task


def test_runs_end_to_end_and_flags_ramp(synth_data, small_ae_kwargs):
    from fmask.stream import prepare
    data = prepare(synth_data, ramp_slope=0.02, ramp_onset=150)
    st = make_strategy("guard_v2", detector_factory("ae", data, **small_ae_kwargs))
    st.fit(data.train, data.calib, seed=0)
    s, a = st.run(data.stream)
    assert len(s) == len(a) == len(data.stream)
    assert np.isfinite(s).all() and set(np.unique(a)) <= {0, 1}
    assert a[150:].sum() >= 1
    assert a[:150].sum() == 0
