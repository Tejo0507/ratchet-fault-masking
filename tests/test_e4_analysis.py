import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e4_analysis", REPO / "scripts" / "e4_analysis.py")
E4 = importlib.util.module_from_spec(spec)
sys.modules["e4_analysis"] = E4
spec.loader.exec_module(E4)

NFP = 100
SEEDS = range(5)
STEP_H = 60.0


def phase_of(fp):
    if fp < 50:
        return "healthy"
    if fp < 80:
        return "leak"
    if fp < 85:
        return "drain_partial"
    if fp < 90:
        return "drain_full"
    return "crash"


def labels_for(fps, id_of):
    rows = []
    for fp in fps:
        for t in range(6):
            cid = id_of(fp, t)
            ph = phase_of(fp)
            rows.append((cid, t, int(ph != "healthy"), cid, float(fp), ph))
    return pd.DataFrame(rows, columns=["cycle_id", "task_id", "label", "order", "time_key", "phase"])


def write_run(d, method, det, strat, seed, lab, shift, alarm_fn, rng):
    fp = lab["time_key"].to_numpy()
    nonh = lab["label"].to_numpy() == 1
    base = 10.0 if method == "core" else 0.0
    score = base + rng.normal(0, 0.5, len(lab)) + shift * nonh
    alarm = alarm_fn(score, fp, nonh, lab["task_id"].to_numpy()).astype(int)
    pd.DataFrame({"method": method, "detector": det, "strategy": strat, "seed": seed,
                  "cycle_id": lab["cycle_id"], "task_id": lab["task_id"], "score": score,
                  "alarm": alarm}).to_csv(d / f"{method}__{det}__{strat}__seed{seed}.csv", index=False)


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "results"
    deep, owa = root / "csv" / "E4_kuka", root / "csv" / "E4_kuka_owa"
    deep.mkdir(parents=True)
    owa.mkdir(parents=True)
    lab_owa = labels_for(range(NFP), lambda fp, t: fp * 6 + t)
    lab_deep = labels_for(range(0, NFP, 2), lambda fp, t: (fp // 2) * 6 + t)
    lab_owa.to_csv(owa / "labels.csv", index=False)
    lab_deep.to_csv(deep / "labels.csv", index=False)
    thr = lambda th: (lambda s, fp, nh, tk: s > th)
    recal = lambda s, fp, nh, tk: nh & (fp >= 72)
    deep_specs = {"frozen": (4.0, thr(12.5)), "finetune": (1.5, thr(11.2)),
                  "finetune_recal": (1.5, recal), "adabn": (2.0, thr(11.5))}
    owa_specs = {
        "oneway": (3.0, lambda s, fp, nh, tk: nh & np.where(tk < 3, fp >= 60, fp >= 70)),
        "symmetric": (3.0, lambda s, fp, nh, tk: nh & (tk >= 3) & (fp >= 75)),
        "frozen": (0.0, lambda s, fp, nh, tk: np.zeros(len(s), bool))}
    for seed in SEEDS:
        for strat, (sh, fn) in deep_specs.items():
            write_run(deep, "core", "ae", strat, seed, lab_deep, sh, fn, np.random.default_rng(100 * seed + len(strat)))
        for mode, (sh, fn) in owa_specs.items():
            write_run(owa, "owa", "phys", mode, seed, lab_owa, sh, fn, np.random.default_rng(7 * seed + len(mode)))
    return root, tmp_path / "tables.md"


def run_main(root, notes, *extra):
    return E4.main(["--root", str(root), "--notes-out", str(notes), "--step-hours", str(STEP_H), *extra])


def test_full_pipeline(fixture, capsys):
    root, notes = fixture
    assert run_main(root, notes) == 0
    out = capsys.readouterr().out
    m = root / "metrics"
    for f in ("per_run", "summary", "task_leak", "task_summary", "predictions"):
        assert (m / f"E4_{f}.csv").exists()
    assert notes.exists() and "P6" in notes.read_text(encoding="utf-8")
    preds = pd.read_csv(m / "E4_predictions.csv")
    assert list(preds["id"]) == [f"P{i}" for i in range(1, 7)]
    assert set(preds["status"]) <= {"CONFIRMED", "NOT CONFIRMED"}
    assert (preds["status"] == "CONFIRMED").all(), preds[["id", "numbers"]].to_string()
    assert out.count("CONFIRMED") >= 6

    pr = pd.read_csv(m / "E4_per_run.csv")
    assert len(pr[pr.method == "combo"]) == 10
    ow = pr[(pr.method == "owa") & (pr.strategy == "oneway")]
    assert (ow["delay_hours"] == 10).all() and (ow["detection_delay"] == 60).all()
    assert (ow["n_alarm_leak"] == 20 * 3 + 10 * 3).all()
    fr = pr[(pr.method == "owa") & (pr.strategy == "frozen")]
    assert (fr["missed"] == 1).all() and fr["detection_delay"].isna().all()
    assert (fr["delay_hours_cens"] == 99 - 50).all()
    co = pr[(pr.method == "combo") & (pr.strategy == "finetune_recal")]
    assert (co["delay_hours"] == 10).all() and (co["n_cycles"] == NFP * 6).all()
    assert co["auroc"].isna().all() and co["masking_leak"].isna().all()
    ae = pr[(pr.method == "core") & (pr.strategy == "finetune_recal")]
    assert (ae["delay_hours"] == 22).all()


def test_masking_and_dc_match_direct_computation(fixture):
    root, notes = fixture
    run_main(root, notes)
    pr = pd.read_csv(root / "metrics" / "E4_per_run.csv")
    d = root / "csv" / "E4_kuka"
    lab = pd.read_csv(d / "labels.csv")

    def joined(strat):
        r = pd.read_csv(d / f"core__ae__{strat}__seed0.csv")
        return r.merge(lab[["cycle_id", "label", "phase"]], on="cycle_id").sort_values("cycle_id")

    a, f = joined("finetune"), joined("frozen")
    ref, leak = (a.label == 0).to_numpy(), (a.phase == "leak").to_numpy()
    za = (a.score - a.score[ref].mean()) / a.score[ref].std(ddof=1)
    zf = (f.score - f.score[ref].mean()) / f.score[ref].std(ddof=1)
    ra = za[leak].mean() - za[ref].mean()
    rf = zf[leak].mean() - zf[ref].mean()
    row = pr[(pr.method == "core") & (pr.strategy == "finetune") & (pr.seed == 0)].iloc[0]
    assert row["masking_leak"] == pytest.approx(1 - ra / rf)
    assert 0.4 < row["masking_leak"] < 0.8
    mu, sd = f.score[ref].mean(), f.score[ref].std(ddof=1)
    zfm, zam = (f.score - mu) / sd, (a.score - mu) / sd
    dc = (np.median(zfm[leak]) - np.median(zfm[ref])) - (np.median(zam[leak]) - np.median(zam[ref]))
    assert row["Dc_leak"] == pytest.approx(dc)
    fz = pr[(pr.method == "core") & (pr.strategy == "frozen")]
    assert fz["masking_leak"].abs().max() < 1e-9 and fz["Dc_leak"].abs().max() < 1e-9
    assert abs(row["mean_z_healthy"]) < 1e-6 and row["alarm_rate_crash"] >= 0


def test_task_breakdown_and_step_flag(fixture):
    root, notes = fixture
    run_main(root, notes)
    t = pd.read_csv(root / "metrics" / "E4_task_leak.csv")
    one = t[(t.strategy == "oneway") & (t.seed == 0)].set_index("task_id")
    assert (one.loc[[0, 1, 2], "n_alarm_leak"] == 20).all()
    assert (one.loc[[0, 1, 2], "n_alarm_leak_after_step"] == 20).all()
    assert (one.loc[[0, 1, 2], "n_alarm_leak_p6"] == 0).all()
    assert (one.loc[[3, 4, 5], "n_alarm_leak"] == 10).all()
    assert (one.loc[[3, 4, 5], "n_alarm_leak_p6"] == 10).all()
    assert list(one["joint"]) == [2, 2, 2, 3, 3, 3]
    run_main(root, notes, "--origin-time", "2022-10-14 15:44")
    t2 = pd.read_csv(root / "metrics" / "E4_task_leak.csv")
    assert (t2.n_alarm_leak == t.n_alarm_leak).all()
    assert (t2.n_alarm_leak_after_step >= t.n_alarm_leak_after_step).all()


def test_combine_zero_order_hold():
    tk = np.arange(6.0)
    lab = lambda t: pd.DataFrame({"time_key": t, "task_id": 0, "label": 0, "phase": "healthy"})
    owa = lab(tk).assign(alarm=0)
    deep_t = np.array([0.0, 2.0, 4.0])
    deep = lab(deep_t).assign(alarm=[0, 1, 0])
    c = E4.combine(owa, deep)
    assert list(c["time_key"]) == list(tk)
    assert list(c["alarm"]) == [0, 0, 1, 1, 0, 0]
    owa2 = owa.assign(alarm=[0, 0, 0, 0, 0, 1])
    assert list(E4.combine(owa2, deep)["alarm"]) == [0, 0, 1, 1, 0, 1]


def test_missing_inputs(fixture, capsys):
    root, notes = fixture
    import shutil
    shutil.rmtree(root / "csv" / "E4_kuka")
    assert run_main(root, notes) == 0
    preds = pd.read_csv(root / "metrics" / "E4_predictions.csv").set_index("id")
    for p in ("P1", "P2", "P5"):
        assert preds.loc[p, "status"] == "NOT CONFIRMED" and "not evaluable" in preds.loc[p, "numbers"]
    assert preds.loc["P3", "status"] == "CONFIRMED" and preds.loc["P6", "status"] == "CONFIRMED"
    shutil.rmtree(root / "csv" / "E4_kuka_owa")
    assert run_main(root, notes) == 1
