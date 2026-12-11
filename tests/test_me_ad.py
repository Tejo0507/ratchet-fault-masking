import numpy as np
import pytest

from fmask.data import me_ad as m

pytestmark = pytest.mark.skipif(
    not (m.cache_dir() / "summary.parquet").exists(),
    reason="ME-AD cache missing: python -m fmask.data.me_ad build")

OPS2 = ["1050", "3000"]


def test_clean_rows_matches_import_data_rules():
    x = np.zeros((300, 36), np.float32)
    x[150, 14] = 250.0
    keep = m.clean_rows(x)
    assert keep[0] == 2 + 25 and keep[-1] == 300 - 2 - 25 - 1
    assert not np.any((keep >= 2 + 148 - 49) & (keep <= 2 + 148 + 49))
    assert len(keep) == (296 - 50) - 99


def test_order_split_and_labels_small():
    cs = m.load_stream(ops=OPS2, max_per_op=80, labels="dataset")
    ids = [c.cycle_id for c in cs]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    tk = [c.meta["time_key"] for c in cs]
    assert all(a <= b for a, b in zip(tk, tk[1:]))
    for op in OPS2:
        js = [c.meta["j"] for c in cs if c.meta["op"] == op]
        assert js == sorted(js) == list(range(80))
    c0 = cs[0]
    assert c0.signals.dtype == np.float32 and c0.signals.shape[1] == 24
    assert {c.meta["split"] for c in cs if c.meta["j"] < 20} == {"train"}
    assert {c.meta["split"] for c in cs if 20 <= c.meta["j"] < 70} == {"calib"}
    assert {c.label for c in cs if c.meta["split"] != "stream"} == {0}
    assert {c.label for c in cs if c.meta["split"] == "stream"} == {-1}


def test_train_size_and_stream_healthy_and_schemes():
    d = m.load_split(ops=["2000"], max_per_op=90, n_train=5, n_stream_healthy=10,
                     labels="progressive")
    assert len(d.train) == 5 and len(d.calib) == 70 - 10 - 20
    assert [c.label for c in d.stream[:10]] == [0] * 10
    assert all(c.label == 1 for c in d.stream[10:])
    assert d.info["response_channels"] == m.response_channels
    assert set(d.info["control_channels"]).isdisjoint(d.info["response_channels"])
    from fmask.data.common import control_indices, effort_indices
    assert [d.channel_names[i] for i in control_indices(d.channel_names)] == m.control_channels
    assert [d.channel_names[i] for i in effort_indices(d.channel_names)] == m.response_channels


def test_dataset_faulty_last50_and_table():
    t = m.cycle_table()
    assert len(t) == 28824 and int(t.bad.sum()) == 18
    assert t.groupby("op").j.apply(lambda s: s.is_monotonic_increasing).all()
    cs = m.load_stream(ops=["3100"], labels="dataset", channels=["tau3_torque"])
    lab = np.array([c.label for c in cs])
    assert (lab == 1).sum() == 50 and (lab[-50:] == 1).all()
    assert (lab == 0).sum() == 70


def test_dataset_mid_labels():
    cs = m.load_stream(ops=["3100"], labels="dataset_mid", channels=["tau3_torque"],
                       n_stream_healthy=25)
    assert {c.label for c in cs if c.meta["split"] != "stream"} == {0}
    cs = [c for c in cs if c.meta["split"] == "stream"]
    lab = np.array([c.label for c in cs])
    tk = np.array([c.meta["time_key"] for c in cs])
    assert (lab == 1).sum() == 50 and (lab[-50:] == 1).all()
    assert ((lab == 0) == ((tk >= m.MID_LO) & (tk < m.MID_HI))).all()
    assert (lab[:25] == -1).all()
    assert (lab == 0).sum() > 100


def test_changepoint_onset_inside_stream():
    cp = m.changepoint_onset()
    assert 0.0 < cp["time_key"] < 1.0
