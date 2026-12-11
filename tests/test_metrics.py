import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fmask_metrics_t", REPO / "src" / "fmask" / "metrics.py")
M = importlib.util.module_from_spec(_spec)
sys.modules["fmask_metrics_t"] = M
_spec.loader.exec_module(M)


def labels_df(n=200, onset=100):
    order = np.arange(n)
    return pd.DataFrame({"cycle_id": order + 1000, "task_id": 0,
                         "label": (order >= onset).astype(int), "order": order})


def run_df(labels, score, alarm=None, method="core", detector="ae", strategy="frozen", seed=0):
    n = len(labels)
    return pd.DataFrame({
        "method": method, "detector": detector, "strategy": strategy, "seed": seed,
        "cycle_id": labels["cycle_id"], "task_id": 0, "score": score,
        "alarm": np.zeros(n, int) if alarm is None else alarm})


def synth_scores(n=200, onset=100, shift=5.0, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 1, n)
    s[onset:] += shift
    return s


def joined(labels, run):
    return M.join_labels(run, labels)


def test_mid_reference_and_slow_phase():
    n = 200
    order = np.arange(n)
    lab = pd.DataFrame({"cycle_id": order + 1000, "task_id": 0, "label": -1, "order": order,
                        "time_key": order / n})
    lab.loc[(order >= 20) & (order < 80), "label"] = 0
    lab.loc[order >= 150, "label"] = 1
    rng = np.random.default_rng(0)
    fz = rng.normal(0, 1, n) + np.where(order >= 80, 3.0, 0.0) + np.where(order >= 150, 5.0, 0.0)
    ad = fz.copy()
    ad[:20] += 50.0
    ad[80:150] -= 3.0
    alarm = np.zeros(n, int)
    alarm[[30, 40, 160]] = 1
    jf, ja = joined(lab, run_df(lab, fz)), joined(lab, run_df(lab, ad, alarm, strategy="finetune"))
    slow = ("time_key", 0.40, None)
    ms = M.masking_score(ja, jf, slow=slow)
    assert abs(ms["masking_score"]) < 1e-9
    assert ms["masking_score_slow"] == pytest.approx(1.0, abs=0.15)
    r = M.run_metrics(ja, slow=slow)
    assert r["false_alarms_per_1000_ref"] == pytest.approx(1000 * 2 / 60)
    assert r["alarm_rate_slow"] == 0.0 and r["detection_delay"] == 10
    assert M.reference_mask(ja, 150, ("order", 20, 80)).sum() == 60
    assert M.reference_mask(ja, 150, "pre").sum() == 60


def test_delay_and_missed():
    lab = labels_df()
    alarm = np.zeros(200, int)
    alarm[50] = 1
    alarm[105] = 1
    r = M.run_metrics(joined(lab, run_df(lab, np.zeros(200), alarm)))
    assert r["onset"] == 100 and r["detection_delay"] == 5 and r["missed"] == 0

    alarm = np.zeros(200, int)
    alarm[100] = 1
    assert M.run_metrics(joined(lab, run_df(lab, np.zeros(200), alarm)))["detection_delay"] == 0

    alarm = np.zeros(200, int)
    alarm[[10, 99]] = 1
    r = M.run_metrics(joined(lab, run_df(lab, np.zeros(200), alarm)))
    assert r["missed"] == 1 and math.isnan(r["detection_delay"])


def test_explicit_onset_overrides_labels():
    lab = labels_df()
    alarm = np.zeros(200, int)
    alarm[120] = 1
    df = joined(lab, run_df(lab, np.zeros(200), alarm))
    assert M.run_metrics(df, onset=110)["detection_delay"] == 10
    assert M.run_metrics(df)["detection_delay"] == 20


def test_false_alarm_rate():
    lab = pd.DataFrame({"cycle_id": np.arange(10), "task_id": 0,
                        "label": [0, 0, 0, 0, 1, 1, 0, 1, 1, 1], "order": np.arange(10)})
    alarm = np.zeros(10, int)
    alarm[[1, 6, 8]] = 1
    r = M.run_metrics(joined(lab, run_df(lab, np.arange(10.0), alarm)))
    assert r["false_alarms_per_1000"] == pytest.approx(1000 * 2 / 5)
    assert r["false_alarms_per_1000_pre"] == pytest.approx(1000 * 1 / 4)
    assert r["detection_delay"] == 2


def test_masking_zero_when_equal():
    lab = labels_df()
    s = synth_scores()
    d = joined(lab, run_df(lab, s))
    assert M.masking_score(d, d)["masking_score"] == pytest.approx(0.0, abs=1e-12)


def test_masking_one_when_adaptive_flat():
    lab = labels_df()
    frozen = joined(lab, run_df(lab, synth_scores(shift=5.0, seed=1)))
    adapt = joined(lab, run_df(lab, synth_scores(shift=0.0, seed=2), strategy="finetune"))
    ms = M.masking_score(adapt, frozen)["masking_score"]
    assert ms == pytest.approx(1.0, abs=0.15)


def test_masking_negative_when_adaptive_rises_more():
    lab = labels_df()
    frozen = joined(lab, run_df(lab, synth_scores(shift=5.0, seed=1)))
    adapt = joined(lab, run_df(lab, synth_scores(shift=10.0, seed=2), strategy="finetune"))
    assert M.masking_score(adapt, frozen)["masking_score"] < -0.5


def test_masking_guard_and_missing_reference():
    lab = labels_df()
    adapt = joined(lab, run_df(lab, synth_scores(), strategy="finetune"))
    assert math.isnan(M.masking_score(adapt, None)["masking_score"])
    const = joined(lab, run_df(lab, np.r_[np.zeros(100), np.ones(100)]))
    assert math.isnan(M.masking_score(const, const)["masking_score"])


def test_masking_blocks_time_resolved():
    lab = labels_df()
    frozen = joined(lab, run_df(lab, synth_scores(shift=5.0, seed=1)))
    s = synth_scores(shift=5.0, seed=1)
    s[100:] = np.where(np.arange(100) < 50, s[100:], np.random.default_rng(3).normal(0, 1, 100))
    adapt = joined(lab, run_df(lab, s, strategy="finetune"))
    b = M.masking_blocks(adapt, frozen, n_blocks=10)
    assert len(b) == 10 and b["n_cycles"].sum() == 100
    assert b["masking_score"].iloc[:5].abs().max() < 1e-9
    assert b["masking_score"].iloc[5:].mean() > 0.8
    assert b["block_start_order"].iloc[0] == 100 and b["block_end_order"].iloc[-1] == 199


def test_ci95_matches_manual():
    x = np.array([3.0, 5.0, 4.0, 8.0, 6.0])
    m, ci = M.mean_ci95(x)
    manual = stats.t.ppf(0.975, 4) * np.std(x, ddof=1) / np.sqrt(5)
    assert m == pytest.approx(5.2) and ci == pytest.approx(manual)
    assert math.isnan(M.mean_ci95([1.0])[1])
    assert M.mean_ci95([1.0, np.nan, 3.0])[0] == pytest.approx(2.0)


def _write_experiment(tmp_path, n_seeds=5, with_frozen=True, core_only=False):
    exp = tmp_path / "csv" / "T"
    exp.mkdir(parents=True)
    lab = labels_df()
    lab.to_csv(exp / "labels.csv", index=False)
    for seed in range(n_seeds):
        if with_frozen:
            method = "core"
            run_df(lab, synth_scores(shift=5, seed=seed), method="core", strategy="frozen", seed=seed) \
                .to_csv(exp / f"core__ae__frozen__seed{seed}.csv", index=False)
        alarm = np.zeros(200, int)
        alarm[100 + seed] = 1
        run_df(lab, synth_scores(shift=2.5, seed=100 + seed), alarm, method="other" if core_only else "core",
               strategy="finetune", seed=seed).to_csv(exp / f"x__ae__finetune__seed{seed}.csv", index=False)
    return exp


def test_experiment_aggregation(tmp_path):
    exp = _write_experiment(tmp_path)
    per_run, blocks = M.compute_experiment(exp)
    assert len(per_run) == 10
    summ = M.aggregate(per_run).set_index("strategy")
    ft = summ.loc["finetune"]
    delays = np.arange(5, dtype=float)
    assert ft["n_seeds"] == 5 and ft["detection_delay_mean"] == pytest.approx(2.0)
    assert ft["detection_delay_ci95"] == pytest.approx(stats.t.ppf(0.975, 4) * delays.std(ddof=1) / np.sqrt(5))
    assert ft["missed_mean"] == 0 and ft["missed_count"] == 0
    assert summ.loc["frozen", "masking_score_mean"] == pytest.approx(0.0, abs=1e-12)
    assert 0.2 < ft["masking_score_mean"] < 0.8
    assert set(blocks["block"]) == set(range(10)) and len(blocks) == 100


def test_core_fallback_and_missing_reference(tmp_path):
    exp = _write_experiment(tmp_path, n_seeds=2, core_only=True)
    per_run, _ = M.compute_experiment(exp)
    ft = per_run[per_run.strategy == "finetune"]
    assert (ft["frozen_ref"] == "core").all() and ft["masking_score"].notna().all()

    tmp2 = tmp_path / "b"
    tmp2.mkdir()
    exp2 = _write_experiment(tmp2, n_seeds=2, with_frozen=False)
    per_run2, blocks2 = M.compute_experiment(exp2)
    assert per_run2["masking_score"].isna().all() and blocks2.empty


def test_single_class_labels_nan():
    lab = labels_df(onset=10_000)
    assert lab["label"].sum() == 0
    alarm = np.zeros(200, int)
    alarm[[3, 7]] = 1
    d = joined(lab, run_df(lab, np.random.default_rng(0).normal(size=200), alarm))
    r = M.run_metrics(d)
    for k in ("auroc", "auprc", "detection_delay", "missed"):
        assert math.isnan(r[k]), k
    assert r["false_alarms_per_1000"] == pytest.approx(10.0)
    assert r["false_alarms_per_1000_pre"] == pytest.approx(10.0)
    assert math.isnan(M.masking_score(d, d)["masking_score"])


def test_auroc_auprc_perfect():
    lab = labels_df()
    r = M.run_metrics(joined(lab, run_df(lab, lab["label"].to_numpy(float))))
    assert r["auroc"] == 1.0 and r["auprc"] == 1.0


def test_cli_end_to_end(tmp_path):
    _write_experiment(tmp_path, n_seeds=3)
    res = subprocess.run([sys.executable, str(REPO / "scripts" / "compute_metrics.py"),
                          "--experiment", "T", "--root", str(tmp_path)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    for name in ("per_run", "summary", "masking_blocks"):
        assert (tmp_path / "metrics" / f"T_{name}.csv").exists()
    s = pd.read_csv(tmp_path / "metrics" / "T_summary.csv")
    assert {"auroc_mean", "auroc_ci95", "masking_score_mean", "n_seeds", "missed_count"} <= set(s.columns)
    assert "finetune" in res.stdout
