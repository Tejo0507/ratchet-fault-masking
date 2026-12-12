import numpy as np

from fmask.oneway import OneWayMonitor


def _stream(n=1500, onset=None, slope=0.0, dip=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    if dip:
        x[200:600] -= np.linspace(0, dip, 400)
        x[600:] -= dip
    if onset is not None:
        k = np.arange(n) - onset
        x += np.where(k > 0, slope * k, 0.0)
    return x[:, None]


def _fit(mode, n):
    cal = np.random.default_rng(99).normal(0, 1, (200, 1))
    return OneWayMonitor(mode=mode, n_boot=100, seed=0).fit(cal, np.zeros(200, int), n)


def test_healthy_stream_rarely_alarms():
    x = _stream()
    for mode in ("oneway", "frozen", "symmetric"):
        _, al = _fit(mode, len(x)).run(x, np.zeros(len(x), int))
        assert al.sum() <= 2, mode


def test_oneway_catches_slow_ramp_that_symmetric_absorbs():
    n, onset, slope = 3000, 500, 0.002
    x = _stream(n, onset, slope)
    _, al_one = _fit("oneway", n).run(x, np.zeros(n, int))
    _, al_sym = _fit("symmetric", n).run(x, np.zeros(n, int))
    assert al_one[onset:].sum() > 0
    assert al_sym[onset:].sum() < al_one[onset:].sum()


def test_oneway_follows_benign_dip_down():
    n = 1500
    x = _stream(n, dip=5.0)
    _, al = _fit("oneway", n).run(x, np.zeros(n, int))
    assert al.sum() <= 2


def test_wear_after_dip_seen_by_oneway_not_frozen():
    n, onset = 2500, 900
    x = _stream(n, onset=onset, slope=0.0025, dip=5.0)
    _, al_one = _fit("oneway", n).run(x, np.zeros(n, int))
    _, al_fro = _fit("frozen", n).run(x, np.zeros(n, int))
    assert al_one[onset:].sum() > 0
    assert al_fro[onset:].sum() == 0


def test_unseen_task_burn_in_has_no_alarms():
    n = 600
    x = _stream(n) + 10.0
    mon = _fit("oneway", n)
    _, al = mon.run(x, np.full(n, 7))
    assert al[:25].sum() == 0
    assert al.sum() <= 2
