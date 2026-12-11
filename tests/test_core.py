import numpy as np
import pandas as pd

from fmask.data.common import fit_scaler, resample, split_by_time
from fmask.data.voraus import inject_ramp, simulate_task_changes, channel_std
from fmask.stream import CSV_COLUMNS, prepare, run_one, detector_factory
from fmask.strategies import make_strategy


def test_resample_and_split(synth_data):
    c = synth_data.train[0]
    r = resample(c, 32)
    assert r.shape == (32, c.signals.shape[1]) and r.dtype == np.float32
    assert np.allclose(r[0], c.signals[0]) and np.allclose(r[-1], c.signals[-1])
    parts = split_by_time(synth_data.stream, [0.5, 0.5])
    assert parts[0][-1].cycle_id < parts[1][0].cycle_id
    assert [c.order for c in synth_data.stream] == list(range(len(synth_data.stream)))


def test_csv_schema(synth_data, small_ae_kwargs, tmp_path):
    df, path, _, _ = run_one(synth_data, "ae", "frozen", 0, "t_schema", out_root=tmp_path,
                             det_kwargs=small_ae_kwargs)
    got = pd.read_csv(path)
    assert list(got.columns) == CSV_COLUMNS
    assert len(got) == len(synth_data.stream)
    assert got.cycle_id.is_monotonic_increasing
    assert set(got.alarm.unique()) <= {0, 1}
    assert path.name == "core__ae__frozen__seed0.csv"
    lab = pd.read_csv(tmp_path / "t_schema" / "labels.csv")
    assert list(lab.columns) == ["cycle_id", "task_id", "label", "order"]


def test_no_leakage(synth_data, small_ae_kwargs):
    ref = fit_scaler(synth_data.train)
    data = prepare(synth_data, ramp_slope=0.5, ramp_onset=0)
    for det in ("ae", "iforest"):
        s = make_strategy("adabn" if det == "ae" else "finetune",
                          detector_factory(det, data, **small_ae_kwargs))
        s.fit(data.train, data.calib, 0)
        s.run(data.stream)
        assert np.allclose(s.det.scaler.mean, ref.mean) and np.allclose(s.det.scaler.std, ref.std)
    assert np.allclose(channel_std(synth_data.train), channel_std(data.train))


def test_frozen_deterministic(synth_data, small_ae_kwargs):
    for det in ("ae", "vae", "iforest"):
        a, *_ = run_one(synth_data, det, "frozen", 3, "x", det_kwargs=small_ae_kwargs, write=False)
        b, *_ = run_one(synth_data, det, "frozen", 3, "x", det_kwargs=small_ae_kwargs, write=False)
        assert np.allclose(a.score.values, b.score.values), det


def test_all_strategies_run(synth_data, small_ae_kwargs):
    data = prepare(synth_data, task_segment=40)
    for st in ("finetune", "taad", "conformal", "conformal_adaptive", "guard_nocusum", "guard_gap",
               "guard_nomk", "guard_noreset", "guard_noupdate"):
        df, *_ = run_one(data, "ae", st, 0, "x", det_kwargs=small_ae_kwargs, write=False)
        assert len(df) == len(data.stream) and np.isfinite(df.score).all(), st


def _guard_alarms(data, kw, onset=None):
    df, _, strat, _ = run_one(data, "ae", "guard", 0, "x", det_kwargs=kw, write=False)
    a = df.alarm.values
    return a, strat


def test_guard_ignores_task_steps_but_catches_ramp(synth_data, small_ae_kwargs):
    steps = prepare(synth_data, task_segment=40, n_tasks=3, offset_std=2.0)
    a, strat = _guard_alarms(steps, small_ae_kwargs)
    assert a.sum() == 0, f"false alarms on pure task steps: {np.flatnonzero(a)}"
    fr, *_ = run_one(steps, "ae", "frozen", 0, "x", det_kwargs=small_ae_kwargs, write=False)
    assert fr.alarm.sum() > 20
    onset = 60
    ramp = prepare(synth_data, ramp_slope=0.02, ramp_onset=onset, task_segment=40, n_tasks=3,
                   offset_std=2.0)
    a, _ = _guard_alarms(ramp, small_ae_kwargs)
    assert a.sum() > 0 and np.flatnonzero(a)[0] >= onset


def test_guard_interleaved_round_robin_tasks(synth_data, small_ae_kwargs):
    steps = prepare(synth_data, task_segment=1, n_tasks=3, offset_std=2.0)
    assert len({c.task_id for c in steps.stream[:3]}) == 3
    a, strat = _guard_alarms(steps, small_ae_kwargs)
    assert a.sum() == 0, f"false alarms on interleaved task steps: {np.flatnonzero(a)}"
    assert set(strat.ref) == {0, 1, 2}
    onset = 60
    ramp = prepare(synth_data, ramp_slope=0.02, ramp_onset=onset, task_segment=1, n_tasks=3,
                   offset_std=2.0)
    a, _ = _guard_alarms(ramp, small_ae_kwargs)
    assert a.sum() > 0 and np.flatnonzero(a)[0] >= onset
    for st in ("guard_nocusum", "guard_nomk", "guard_noreset", "guard_noupdate", "guard_gap"):
        df, *_ = run_one(ramp, "ae", st, 0, "x", det_kwargs=small_ae_kwargs, write=False)
        assert len(df) == len(ramp.stream) and np.isfinite(df.score).all(), st
