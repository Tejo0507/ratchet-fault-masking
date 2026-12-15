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


def test_oneway_slow_healthy_dip_and_wear_after_dip():
    x = _stream()
    _, al = _fit("oneway_slow", len(x)).run(x, np.zeros(len(x), int))
    assert al.sum() <= 2
    n = 1500
    _, al = _fit("oneway_slow", n).run(_stream(n, dip=5.0), np.zeros(n, int))
    assert al.sum() <= 2
    n, onset = 2500, 900
    x = _stream(n, onset=onset, slope=0.0025, dip=5.0)
    _, al = _fit("oneway_slow", n).run(x, np.zeros(n, int))
    assert al[:onset].sum() == 0 and al[onset:].sum() > 0


def test_oneway_slow_threshold_not_above_oneway():
    n = 3000
    assert _fit("oneway_slow", n).threshold <= _fit("oneway", n).threshold


def test_oneway_db_deadband_and_threshold():
    n = 3000
    mon = _fit("oneway_db", n)
    assert mon.db_delta > 0
    assert mon.threshold <= _fit("oneway_slow", n).threshold
    x = _stream(n)
    _, al = mon.run(x, np.zeros(n, int))
    assert al.sum() <= 2


def test_oneway_db_absorbs_dip_and_sees_wear_after_it():
    n = 1500
    _, al = _fit("oneway_db", n).run(_stream(n, dip=5.0), np.zeros(n, int))
    assert al.sum() <= 2
    n, onset = 2500, 900
    x = _stream(n, onset=onset, slope=0.0025, dip=5.0)
    _, al = _fit("oneway_db", n).run(x, np.zeros(n, int))
    assert al[:onset].sum() == 0 and al[onset:].sum() > 0


def test_covariate_residuals_sign_constraint():
    from fmask.oneway import covariate_residuals
    rng = np.random.default_rng(0)
    c = rng.uniform(20, 45, 400)
    t = np.zeros(400, int)
    cold_high = (-0.2 * c + rng.normal(0, 0.05, 400))[:, None]
    hot_high = (0.2 * c + rng.normal(0, 0.05, 400))[:, None]
    r1, _, b1 = covariate_residuals(cold_high, t, c, cold_high, t, c)
    r2, _, b2 = covariate_residuals(hot_high, t, c, hot_high, t, c)
    assert abs(b1[0, 0] + 0.2) < 0.01 and np.std(r1) < 0.1
    assert b2[0, 0] == 0.0 and np.allclose(r2, hot_high)


def test_unseen_task_burn_in_has_no_alarms():
    n = 600
    x = _stream(n) + 10.0
    mon = _fit("oneway", n)
    _, al = mon.run(x, np.full(n, 7))
    assert al[:25].sum() == 0
    assert al.sum() <= 2


def test_cox_stuart_statistic_values():
    from fmask.oneway import cox_stuart_z
    up = np.arange(40, dtype=float)[:, None]
    assert np.isclose(cox_stuart_z(up), np.sqrt(20))
    assert np.isclose(cox_stuart_z(-up), -np.sqrt(20))
    assert cox_stuart_z(up[:19]) == 0.0
    odd = np.arange(41, dtype=float)[:, None]
    assert np.isclose(cox_stuart_z(odd), np.sqrt(20))
    two = np.hstack([-up, up])
    assert np.isclose(cox_stuart_z(two), np.sqrt(20))


def test_coxstuart_mode_healthy_and_ramp():
    x = _stream()
    _, al = _fit("coxstuart", len(x)).run(x, np.zeros(len(x), int))
    assert al.sum() <= 2
    n, onset = 3000, 500
    x = _stream(n, onset, 0.002)
    _, al = _fit("coxstuart", n).run(x, np.zeros(n, int))
    assert al[:onset].sum() == 0 and al[onset:].sum() > 0


def _joints(n, J=6, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (n, J))


def test_peer_contrast_common_mode_invariance_and_local_wear():
    from fmask.oneway import PeerContrast
    cal, x = _joints(300, seed=1), _joints(500, seed=2)
    pc = PeerContrast().fit(cal, np.zeros(300, int))
    t = np.zeros(500, int)
    d0 = pc.transform(x, t)
    shift = np.linspace(-4, 4, 500)[:, None]
    sd = cal.std(0)
    assert np.allclose(pc.transform(x + shift * sd, t), d0)
    w = x.copy()
    w[:, 2] += 3.0 * sd[2]
    dw = pc.transform(w, t)
    assert np.allclose(dw[:, 2] - d0[:, 2], 3.0, atol=1e-9)
    others = np.delete(np.abs(dw - d0), 2, axis=1)
    assert np.median(others) < 1.0


def test_ratchet_p_ignores_common_mode_return_but_sees_local_wear():
    from fmask.oneway import PeerContrast
    n, J = 1500, 6
    cal = _joints(200, J, seed=99)
    tc, ts = np.zeros(200, int), np.zeros(n, int)
    x = _joints(n, J, seed=3)
    x[100:700] -= 3.0
    pc = PeerContrast().fit(cal, tc)
    mon = OneWayMonitor(mode="oneway", n_boot=100, seed=0).fit(pc.transform(cal, tc), tc, n)
    _, al = mon.run(pc.transform(x, ts), ts)
    assert al.sum() <= 2
    plain = OneWayMonitor(mode="oneway", n_boot=100, seed=0).fit(cal, tc, n)
    assert plain.run(x, ts)[1][700:].sum() > 0
    onset = 800
    y = _joints(n, J, seed=4)
    y[onset:, 3] += 0.01 * np.arange(n - onset)
    _, al = mon.run(pc.transform(y, ts), ts)
    assert al[:onset].sum() == 0 and al[onset:].sum() > 0


def _first(al, start):
    hit = np.flatnonzero(al[start:])
    return int(hit[0]) if len(hit) else None


def test_ratchet2_joint_thresholds_familywise():
    from fmask.oneway import OneWayMonitor as M
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (2000, 3))
    h = M._joint_thresholds(X, 0.05)
    assert np.mean(np.any(X > h, axis=1)) <= 0.05
    assert np.all(h < X.max(0))


def test_ratchet2_healthy_and_unseen_task():
    n = 1500
    mon = _fit("ratchet2", n)
    assert mon.h_ch is not None and len(mon.h_ch) == 3
    _, al = mon.run(_stream(n), np.zeros(n, int))
    assert al.sum() <= 2
    x = _stream(600) + 10.0
    _, al = _fit("ratchet2", 600).run(x, np.full(600, 7))
    assert al[:25].sum() == 0 and al.sum() <= 2


def test_ratchet2_slow_ramp_and_wear_after_dip():
    n, onset = 2500, 900
    x = _stream(n, onset=onset, slope=0.0025, dip=5.0)
    _, al = _fit("ratchet2", n).run(x, np.zeros(n, int))
    assert al[:onset].sum() == 0 and al[onset:].sum() > 0


def test_ratchet2_faster_than_v1_on_abrupt_jump():
    n, onset = 1500, 700
    x = _stream(n, seed=5)
    x[onset:] += 4.0
    t = np.zeros(n, int)
    d2 = _first(_fit("ratchet2", n).run(x, t)[1], onset)
    d1 = _first(_fit("oneway", n).run(x, t)[1], onset)
    assert d2 is not None and d1 is not None and d2 < d1


def test_ratchet2x_attribution_names_the_worn_joint():
    from fmask.oneway import PeerContrast
    n, onset, J = 1200, 500, 6
    cal, x = _joints(400, seed=11), _joints(n, seed=12)
    x[onset:, 2] += 0.01 * np.arange(n - onset)
    pc = PeerContrast().fit(cal, np.zeros(400, int))
    aug = lambda h, t: np.hstack([h, pc.transform(h, t)])
    t0, t = np.zeros(400, int), np.zeros(n, int)
    mon = OneWayMonitor(mode="ratchet2", n_boot=60, seed=0).fit(aug(cal, t0), t0, n)
    _, al = mon.run(aug(x, t), t)
    first = onset + _first(al, onset)
    assert mon.alarm_col[first] % J == 2
    assert np.all(mon.alarm_col[al == 0] == -1)


def test_ratchet2_rate_estimate_orders_wear_rates():
    n, onset = 1500, 400
    cal = np.random.default_rng(3).normal(0, 1, (400, 2))
    mon = OneWayMonitor(mode="ratchet2", n_boot=60, seed=0).fit(cal, np.zeros(400, int), n)
    rates = []
    for s in (0.005, 0.02):
        x = np.random.default_rng(4).normal(0, 1, (n, 2))
        x[onset:, 0] += s * np.arange(n - onset)
        _, al = mon.run(x, np.zeros(n, int))
        rates.append(mon.alarm_rate[onset + _first(al, onset)])
    assert 0 < rates[0] < rates[1]


def test_ratchet2_full_rearm_keeps_first_alarm_and_stops_repeat_alarms():
    n, onset = 1200, 300
    cal = np.random.default_rng(5).normal(0, 1, (400, 2))
    x = np.random.default_rng(6).normal(0, 1, (n, 2))
    x[onset:onset + 30, 0] += 4.0
    out = {}
    for rearm in ("slow", "all"):
        mon = OneWayMonitor(mode="ratchet2", n_boot=60, seed=0, r2_rearm=rearm).fit(cal, np.zeros(400, int), n)
        out[rearm] = (mon.h_ch.copy(), mon.run(x, np.zeros(n, int))[1])
    np.testing.assert_array_equal(out["slow"][0], out["all"][0])
    first = [int(np.flatnonzero(al)[0]) for _, al in out.values()]
    assert first[0] == first[1]
    win = slice(onset, onset + 40)
    assert out["all"][1][win].sum() < out["slow"][1][win].sum()


def _ar1(n, phi, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    e = rng.normal(0, np.sqrt(1 - phi ** 2), n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_block_length_estimator_tracks_dependence():
    from fmask.oneway import optimal_block_length as b
    assert b(_ar1(4000, 0.0, 1)) < 3 < b(_ar1(4000, 0.5, 1)) < b(_ar1(4000, 0.9, 1))


def test_sieve_recovers_ar1_and_keeps_cross_correlation():
    from fmask.oneway import _fit_sieve, _sim_sieve
    a = _ar1(3000, 0.7, 2)
    X = np.column_stack([a, a + 0.3 * np.random.default_rng(3).normal(size=3000)])
    sv = _fit_sieve(X)
    assert abs(sv["coefs"][0][0] - 0.7) < 0.05
    Y = _sim_sieve(sv, 20000, np.random.default_rng(4))
    assert abs(np.corrcoef(Y[1:, 0], Y[:-1, 0])[0, 1] - 0.7) < 0.05
    assert np.corrcoef(Y[:, 0], Y[:, 1])[0, 1] > 0.8


def test_stationary_sampler_shape_and_values():
    pool = np.arange(30, dtype=float)[:, None]
    m = OneWayMonitor(mode="ratchet2", block=5)
    s = m._stationary_sample(pool, 200, np.random.default_rng(0))
    assert s.shape == (200, 1) and set(s[:, 0]) <= set(pool[:, 0])


def test_default_calibration_unchanged_and_ratchet2e_raises_thresholds():
    n = 600
    cal = np.random.default_rng(99).normal(0, 1, (45, 1))
    a = OneWayMonitor(mode="ratchet2", n_boot=60, seed=0).fit(cal, np.zeros(45, int), n)
    b = OneWayMonitor(mode="ratchet2", n_boot=60, seed=0, calib="mbb").fit(cal, np.zeros(45, int), n)
    assert np.array_equal(a.h_ch, b.h_ch)
    e = OneWayMonitor(mode="ratchet2e", n_boot=60, seed=0).fit(cal, np.zeros(45, int), n)
    assert e.h_ch[-1] > a.h_ch[-1]
    x = _stream(n, onset=300, slope=0.02)
    assert e.run(x, np.zeros(n, int))[1][300:].sum() > 0
