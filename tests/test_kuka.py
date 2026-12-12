from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from fmask.data import kuka

MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
T_SEG = 400


def stem_of(t: datetime) -> str:
    return f"F_{t.day:02d}_{MON[t.month - 1]}_{t.year}_{t.hour:02d}_{t.minute:02d}_{t.second:02d}"


def write_fp(root, t: datetime, temp_j3=45.0, scale=1.0, tmp=False):
    d = {"name": np.array("x"), "props": np.array([10240.0, 1000.0, 1.0], np.float32)}
    for tag in kuka.TAGS:
        curr = np.tile(np.array([2.0, 3.0, 1.0], np.float32) * scale, (T_SEG, 1))
        acc = np.tile(np.array([0.5] * 3 + [1.0] * 3, np.float16), (T_SEG, 1))
        accf = np.zeros((6, 10), np.float32)
        accf[:3, 0], accf[3:, 0] = 0.3, 0.4
        accf[:3, 7:10], accf[3:, 7:10] = 0.01, 0.02
        d[f"curr_{tag}"], d[f"acc1k_{tag}"], d[f"accf_{tag}"] = curr, acc, accf
        d[f"rtd_{tag}"] = np.array([30.0, temp_j3, 25.0], np.float32)
    path = root / (stem_of(t) + (".tmp.npz" if tmp else ".npz"))
    np.savez(path, **d)
    return path


TIMES = [datetime(2022, 10, 13, 16, 0), datetime(2022, 10, 20, 8, 0),
         datetime(2022, 11, 9, 23, 59), datetime(2022, 11, 10, 0, 0),
         datetime(2022, 11, 23, 12, 0), datetime(2022, 11, 24, 0, 0),
         datetime(2022, 12, 5, 12, 0), datetime(2023, 1, 19, 19, 13),
         datetime(2023, 1, 19, 19, 14), datetime(2023, 3, 1, 0, 0),
         datetime(2023, 4, 21, 0, 0), datetime(2023, 4, 25, 0, 0),
         datetime(2023, 5, 10, 0, 0)]


@pytest.fixture()
def env(tmp_path):
    root, cache = tmp_path / "extracted", tmp_path / "cache"
    root.mkdir()
    for i, t in enumerate(TIMES):
        write_fp(root, t, scale=1.0 + 0.01 * i)
    write_fp(root, datetime(2022, 12, 1, 0, 0), temp_j3=30.0)
    write_fp(root, datetime(2022, 12, 2, 0, 0), tmp=True)
    return root, cache


def test_stem_phase_split_helpers():
    assert kuka.parse_stem("F_01_Dec_2022_01_00_12") == datetime(2022, 12, 1, 1, 0, 12)
    assert kuka.phase_of(datetime(2023, 1, 19, 19, 13)) == "healthy"
    assert kuka.phase_of(datetime(2023, 1, 19, 19, 13, 1)) == "leak"
    assert kuka.phase_of(datetime(2023, 4, 25)) == "drain_full"
    assert kuka.phase_of(datetime(2023, 4, 26, 13, 16)) == "crash"
    assert kuka.split_of(datetime(2022, 11, 9, 23, 59)) == "train"
    assert kuka.split_of(datetime(2022, 11, 10)) == "calib"
    assert kuka.split_of(datetime(2022, 11, 24)) == "stream"


def test_moving_rms_matches_naive():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(333, 3))
    e = kuka.moving_rms(x)
    starts = range(0, 333 - kuka.WIN + 1, kuka.HOP)
    ref = np.stack([np.sqrt(np.mean(x[s:s + kuka.WIN] ** 2, 0)) for s in starts])
    assert e.shape == ref.shape and np.allclose(e, ref, atol=1e-5)
    assert kuka.moving_rms(x[:20]).shape == (1, 3)


def test_load_split_structure(env):
    root, cache = env
    d = kuka.load_split(root=root, cache=cache)
    assert d.channel_names == kuka.CHANNEL_NAMES and len(d.channel_names) == 8
    n_fp = {k: len(v) // 6 for k, v in dict(train=d.train, calib=d.calib, stream=d.stream).items()}
    assert (n_fp["train"], n_fp["calib"], n_fp["stream"]) == (3, 2, 8)
    allc = d.train + d.calib + d.stream
    ids = [c.cycle_id for c in allc]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    for part in (d.train, d.calib, d.stream):
        assert [c.order for c in part] == list(range(len(part)))
        keys = [(c.meta["time"], c.task_id) for c in part]
        assert keys == sorted(keys)
        assert [c.task_id for c in part[:6]] == [0, 1, 2, 3, 4, 5]
    c = d.train[0]
    assert c.signals.dtype == np.float32 and c.signals.shape == ((T_SEG - kuka.WIN) // kuka.HOP + 1, 8)
    assert c.meta["time_key"] == 0.0 and d.train[6].meta["time_key"] == pytest.approx(7 * 24 - 8)
    assert c.meta["joint"] == 2 and c.meta["speed"] == 10 and d.train[5].meta["joint"] == 3
    assert np.allclose(c.signals[:, :2], [2.0, 3.0]) and np.allclose(c.signals[:, 2:5], 0.5) \
        and np.allclose(c.signals[:, 5:], 1.0)
    assert {c.label for c in d.train + d.calib} == {0}
    assert {c.meta["split"] for c in d.stream} == {"stream"}


def test_labels_and_phases(env):
    root, cache = env
    d = kuka.load_split(root=root, cache=cache)
    ph = {c.meta["time"]: (c.meta["phase"], c.label) for c in d.stream}
    assert ph[datetime(2023, 1, 19, 19, 13)] == ("healthy", 0)
    assert ph[datetime(2023, 1, 19, 19, 14)] == ("leak", 1)
    assert ph[datetime(2023, 4, 21)] == ("drain_partial", 1)
    assert ph[datetime(2023, 4, 25)] == ("drain_full", 1)
    assert ph[datetime(2023, 5, 10)] == ("crash", 1)
    lt = kuka.labels_table(d.stream)
    assert list(lt.columns) == ["cycle_id", "task_id", "label", "order", "time_key", "phase"]
    assert len(lt) == len(d.stream) and set(lt.phase) <= set(kuka.PHASE_NAMES)


def test_temperature_filter_and_stride(env):
    root, cache = env
    f = kuka.load_stream(root=root, cache=cache)
    nf = kuka.load_stream(filter=False, root=root, cache=cache)
    assert len(nf) - len(f) == 6 and {c.meta["temp_j3"] for c in nf} >= {30.0}
    assert all(c.meta["temp_j3"] >= kuka.TEMP_MIN_J3 for c in f)
    assert nf[0].meta["time_key"] == f[0].meta["time_key"] == 0.0
    s2 = kuka.load_stream(stride=2, root=root, cache=cache)
    assert [c.meta["fingerprint"] for c in s2][::6] == list(range(7))
    assert [c.meta["stem"] for c in s2][::6] == [c.meta["stem"] for c in f][::12]
    assert [c.cycle_id for c in s2] == list(range(len(s2)))
    assert "F_02_Dec_2022_00_00_00" not in {c.meta["stem"] for c in nf}


def test_wear_indicators(env):
    root, cache = env
    d = kuka.load_split(root=root, cache=cache, with_signals=False)
    assert d.train[0].signals.shape == (0, 8)
    w = kuka.wear_indicators(d.train)
    assert w.shape == (len(d.train), 3)
    assert w[0] == pytest.approx([2.0, np.log(np.sqrt(3) * 0.3), np.log(0.09)], abs=1e-5)
    assert w[3] == pytest.approx([3.0, np.log(np.sqrt(3) * 0.4), np.log(0.18)], abs=1e-5)
    assert np.isfinite(w).all()
    assert w[6, 0] > w[0, 0]


def test_index_cache_rebuilds_with_new_files(env):
    root, cache = env
    n0 = len(kuka.build_index(root, cache))
    assert n0 == len(TIMES) + 1 and any(cache.glob("index*.parquet"))
    write_fp(root, datetime(2023, 6, 1, 0, 0))
    idx = kuka.build_index(root, cache)
    assert len(idx) == n0 + 1 and idx["t"].is_monotonic_increasing
    (root / (stem_of(datetime(2023, 6, 1, 0, 0)) + ".npz")).unlink()
    assert len(kuka.build_index(root, cache)) == n0
    d = kuka.load_split(root=root, cache=cache)
    assert len(d.train + d.calib + d.stream) == 6 * len(TIMES)


def test_corrupt_file_is_skipped(env):
    root, cache = env
    (root / (stem_of(datetime(2023, 6, 2)) + ".npz")).write_bytes(b"not a zip")
    with pytest.warns(UserWarning, match="unreadable"):
        idx = kuka.build_index(root, cache)
    assert len(idx) == len(TIMES) + 1


def test_load_dataset_registry(env, monkeypatch):
    root, cache = env
    data = root.parent / "data"
    (data / "kuka_awt").mkdir(parents=True)
    root.rename(data / "kuka_awt" / "extracted")
    monkeypatch.setenv("FMASK_DATA", str(data))
    monkeypatch.setenv("FMASK_KUKA_CACHE", str(cache))
    from fmask.stream import load_dataset
    d = load_dataset("kuka", stride=1)
    assert len(d.stream) == 48 and d.info["stride"] == 1 and isinstance(d.stream[0].meta["wear"], np.ndarray)
    assert isinstance(pd.read_parquet(cache / "index.parquet"), pd.DataFrame)
