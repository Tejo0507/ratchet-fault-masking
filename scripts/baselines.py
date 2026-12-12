from __future__ import annotations

import contextlib
import io
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from fmask import metrics as M
import compute_metrics

CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
LAM = 0.2
ALPHA = 0.01
NS = [100, 50, 200]
COLS = ["method", "detector", "strategy", "seed", "cycle_id", "task_id", "score", "alarm"]
E1_FLAGS = ["--ref", "label0", "--slow-time", "0.80", "1.01"]
E2_FLAGS = ["--ref", "label0"]
SETS = [f"{c}_s{s:g}" for c in ("tasks", "notask") for s in (0.02, 0.01, 0.005, 0.002, 0.001)]
COMPARE = ["conformal_adaptive", "finetune_recal", "guard", "guard_v2"]
ZERO_ST = ["frozen", "frozen_ewma", "frozen_recheck100", "frozen_recheck50", "frozen_recheck200",
           "frozen_recheckall100"]


def frozen_threshold(score, alarm):
    a = alarm.astype(bool)
    if a.any() and (~a).any():
        assert score[~a].max() < score[a].min(), "frozen alarms are not a single threshold"


def ewma(score, task, cal, lam=LAM, alpha=ALPHA):
    s = score.astype(float)
    mu0, sd0 = s[cal].mean(), s[cal].std(ddof=1)
    x = np.empty_like(s)
    for t in np.unique(task):
        m = task == t
        c = m & cal
        mu, sd = (s[c].mean(), s[c].std(ddof=1)) if c.sum() >= 2 else (mu0, sd0)
        if not np.isfinite(sd) or sd <= 0:
            mu, sd = mu0, sd0
        x[m] = (s[m] - mu) / sd
    e = np.empty_like(x)
    prev = {}
    for i in range(len(x)):
        t = task[i]
        e[i] = lam * x[i] + (1 - lam) * prev.get(t, 0.0)
        prev[t] = e[i]
    limit = float(np.percentile(e[cal], 100 * (1 - alpha)))
    return e, (e > limit).astype(int), limit


def recheck(score, frozen_alarm, n, alpha=ALPHA, exclude_alarmed=True):
    s = score.astype(float)
    alarm = frozen_alarm.astype(int).copy()
    thr = None
    for k in range(n, len(s), n):
        w = s[k - n:k][alarm[k - n:k] == 0] if exclude_alarmed else s[k - n:k]
        if len(w):
            thr = float(np.percentile(w, 100 * (1 - alpha)))
        if thr is not None:
            alarm[k:k + n] = (s[k:k + n] > thr).astype(int)
    return alarm


def build_folder(src: Path, out: Path, cal_fn, refcal_fn=None):
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "labels.csv", out / "labels.csv")
    lab = pd.read_csv(src / "labels.csv")
    files = sorted(src.glob("core__*__frozen__seed*.csv"))
    for f in files:
        run = pd.read_csv(f)
        det, seed = run.detector[0], int(run.seed[0])
        j = run[["cycle_id"]].merge(lab, on="cycle_id", how="left")
        assert len(j) == len(run) and np.all(np.diff(j["order"].to_numpy()) > 0), "CSV not in stream order"
        score, alarm, task = run.score.to_numpy(float), run.alarm.to_numpy(int), run.task_id.to_numpy()
        frozen_threshold(score, alarm)
        outs = {"frozen": (score, alarm)}
        e, a, _ = ewma(score, task, cal_fn(j))
        outs["frozen_ewma"] = (e, a)
        if refcal_fn is not None:
            e2, a2, _ = ewma(score, task, refcal_fn(j))
            outs["frozen_ewma_refcal"] = (e2, a2)
        for n in NS:
            outs[f"frozen_recheck{n}"] = (score, recheck(score, alarm, n))
        outs["frozen_recheckall100"] = (score, recheck(score, alarm, 100, exclude_alarmed=False))
        for st, (sc, al) in outs.items():
            df = run.copy()
            df["method"], df["strategy"], df["score"], df["alarm"] = "baseline", st, sc, al
            if st == "frozen":
                df["score"] = run.score
            df[COLS].to_csv(out / f"baseline__{det}__{st}__seed{seed}.csv", index=False)
    return len(files)


def run_compute_metrics(exp, flags):
    (MET / exp).parent.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = compute_metrics.main(["--experiment", exp, *flags])
    assert rc == 0, exp
    return pd.read_csv(MET / f"{exp}_per_run.csv")


NUM = ["detection_delay", "missed", "false_alarms_per_1000", "false_alarms_per_1000_pre",
       "false_alarms_per_1000_ref", "alarm_rate_slow", "auroc", "auprc", "rise_adaptive",
       "rise_frozen", "masking_score", "rise_slow_adaptive", "rise_slow_frozen", "masking_score_slow"]


def same(a: pd.DataFrame, b: pd.DataFrame, keys, cols) -> tuple[bool, float]:
    m = a.merge(b, on=keys, suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        return False, float("inf")
    worst = 0.0
    for c in cols:
        x, y = m[c + "_a"].to_numpy(float), m[c + "_b"].to_numpy(float)
        if not np.array_equal(np.isnan(x), np.isnan(y)):
            return False, float("inf")
        ok = ~np.isnan(x)
        if ok.any():
            worst = max(worst, float(np.max(np.abs(x[ok] - y[ok]))))
    return worst <= 1e-9, worst


def fmt(m, c, d=1):
    if not np.isfinite(m):
        return "–"
    return f"{m:.{d}f}" if not np.isfinite(c) else f"{m:.{d}f} ± {c:.{d}f}"


def summary_rows(pr: pd.DataFrame, slow=False) -> pd.DataFrame:
    s = M.aggregate(pr.assign(method="x"))
    if slow:
        r = pr.groupby(["detector", "strategy"])[["rise_slow_frozen", "rise_slow_adaptive"]].mean()
        s = s.merge(r.reset_index(), on=["detector", "strategy"], how="left")
    return s


ORDER = ["frozen", "frozen_ewma", "frozen_ewma_refcal", "frozen_recheck100", "frozen_recheck50",
         "frozen_recheck200", "frozen_recheckall100", "conformal_adaptive", "finetune", "taad", "finetune_recal", "guard", "guard_v2"]


def _ord(s):
    return s.assign(_o=s.strategy.map({k: i for i, k in enumerate(ORDER)}).fillna(99)) \
            .sort_values(["detector", "_o"]).drop(columns="_o")


def table_e1(s: pd.DataFrame) -> str:
    lines = ["| det | strategy | delay (n det.) | missed | FA/1000 ref | AUROC | mask final | alarm slow |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in _ord(s).iterrows():
        mask = "n/a" if r.strategy.startswith(("guard", "frozen_ewma")) else fmt(r.masking_score_mean, r.masking_score_ci95, 2)
        lines.append(f"| {r.detector} | {r.strategy} | {fmt(r.detection_delay_mean, r.detection_delay_ci95, 0)} "
                     f"({r.detection_delay_n}) | {r.missed_count}/{r.n_seeds} | "
                     f"{fmt(r.false_alarms_per_1000_ref_mean, r.false_alarms_per_1000_ref_ci95)} | "
                     f"{fmt(r.auroc_mean, r.auroc_ci95, 2)} | {mask} | "
                     f"{fmt(r.alarm_rate_slow_mean, r.alarm_rate_slow_ci95, 3)} |")
    return "\n".join(lines)


def pivot_e2(s: pd.DataFrame, cond, det) -> str:
    g = s[(s.condition == cond) & (s.detector == det)]
    slopes = sorted(g.slope.unique(), reverse=True)
    lines = [f"**{cond}, {det}**, cell = delay (missed k/5) ; FA/1000 ; AUROC",
             "| strategy | " + " | ".join(f"s={x:g}" for x in slopes) + " |", "|---" * (len(slopes) + 1) + "|"]
    for st in [x for x in ORDER if x in set(g.strategy)]:
        cells = []
        for sl in slopes:
            r = g[(g.strategy == st) & (g.slope == sl)]
            if r.empty:
                cells.append("–")
                continue
            r = r.iloc[0]
            d = "–" if not np.isfinite(r.detection_delay_mean) else f"{r.detection_delay_mean:.0f}"
            cells.append(f"{d} ({r.missed_count}) ; {r.false_alarms_per_1000_mean:.0f} ; {r.auroc_mean:.2f}")
        lines.append(f"| {st} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ok_all = True
    for tag, src, dsrc, out, guardv2 in [("E1f1", "E1f1_mid", "E1f1_dataset", "E1f1_baselines", "E1_guardv2/f1_mid"),
                                         ("E1all16", "E1_mid", "E1_dataset", "E1_baselines", "E1_guardv2/all16_mid")]:
        head = pd.read_csv(CSV / dsrc / "labels.csv")
        head_ids = set(head.loc[head.label == 0, "cycle_id"])
        n = build_folder(CSV / src, CSV / out, lambda j: j.cycle_id.isin(head_ids).to_numpy(),
                         refcal_fn=lambda j: (j.label == 0).to_numpy())
        pr = run_compute_metrics(out, E1_FLAGS)
        old = pd.read_csv(MET / f"{src}_per_run.csv")
        a = pr[pr.strategy == "frozen"].drop(columns="method")
        b = old[(old.strategy == "frozen") & (old.method == "core")].drop(columns="method")
        ok, worst = same(a, b, ["detector", "strategy", "seed"], NUM)
        ok_all &= ok
        print(f"\n## {tag}: {n} frozen runs -> results/csv/{out}; plain-frozen reproduction "
              f"vs results/metrics/{src}_per_run.csv: {'IDENTICAL' if ok else 'DIFFERENT'} (max abs diff {worst:.1e})")
        lab = pd.read_csv(CSV / src / "labels.csv")
        for det in ("ae", "vae", "iforest"):
            zs, ewr = [], []
            for f in sorted((CSV / src).glob(f"core__{det}__frozen__seed*.csv")):
                r = pd.read_csv(f).merge(lab[["cycle_id", "label"]], on="cycle_id")
                h = r.cycle_id.isin(head_ids)
                mu, sd = r[h].groupby("task_id").score.mean(), r[h].groupby("task_id").score.std()
                x = (r.score - r.task_id.map(mu)) / r.task_id.map(sd)
                zs.append(x[r.label == 0].mean())
                ewr.append((r[r.label == 0].groupby("task_id").score.std() / sd).mean())
            print(f"diag {det}: mean frozen score in the reference window = {np.mean(zs):.2f} head-sd above "
                  f"the head mean (per task, mean over seeds); ref-window sd / head sd = {np.mean(ewr):.2f}")
        comp = pd.concat([pr, old[old.strategy.isin(COMPARE + ["finetune", "taad"]) & (old.method == "core")],
                          pd.read_csv(MET / f"{guardv2}_per_run.csv")], ignore_index=True)
        s = summary_rows(comp, slow=True)
        s.to_csv(MET / f"baselines_comparison_{tag}.csv", index=False)
        print(table_e1(s))

    for tag, src, out, gv2 in [("E2", "E2_ramp", "E2_baselines", "E2_guardv2"),
                               ("E2L", "E2L_ramp", "E2L_baselines", None)]:
        frames = []
        for st in SETS:
            n = build_folder(CSV / src / st, CSV / out / st,
                             lambda j: ((j.label == 0) & (j.order < j.loc[j.label == 1, "order"].min())).to_numpy())
            pr = run_compute_metrics(f"{out}/{st}", E2_FLAGS)
            cond, slope = st.rsplit("_s", 1)
            pr.insert(0, "slope", float(slope))
            pr.insert(0, "condition", cond)
            frames.append(pr)
        allpr = pd.concat(frames, ignore_index=True)
        allpr.to_csv(MET / f"{out}_per_run.csv", index=False)
        old = pd.read_csv(MET / f"{src}_per_run.csv")
        a = allpr[allpr.strategy == "frozen"].drop(columns="method")
        b = old[(old.strategy == "frozen") & (old.method == "core")].drop(columns="method")
        ok, worst = same(a, b, ["condition", "slope", "detector", "strategy", "seed"], NUM)
        ok_all &= ok
        print(f"\n## {tag}: {len(SETS)} sets -> results/csv/{out}; plain-frozen reproduction vs "
              f"results/metrics/{src}_per_run.csv: {'IDENTICAL' if ok else 'DIFFERENT'} (max abs diff {worst:.1e})")
        parts = [allpr, old[old.strategy.isin(COMPARE) & (old.method == "core")]]
        if gv2:
            parts.append(pd.read_csv(MET / f"{gv2}_per_run.csv"))
        comp = pd.concat(parts, ignore_index=True)
        rows = []
        for (c, sl), g in comp.groupby(["condition", "slope"]):
            s = summary_rows(g)
            s.insert(0, "slope", sl)
            s.insert(0, "condition", c)
            rows.append(s)
        s = pd.concat(rows, ignore_index=True)
        s.to_csv(MET / f"baselines_comparison_{tag}.csv", index=False)
        for cond in ("tasks", "notask"):
            for det in ("ae", "iforest"):
                print()
                print(pivot_e2(s, cond, det))

    print("\n## Zero-drift control (no ramp): alarms per 1000 healthy cycles at stream order >= 120 "
          "(out of sample), mean ± 95% CI over 5 seeds")
    print("| stream | cond | det | " + " | ".join(ZERO_ST) + " |")
    print("|---" * (len(ZERO_ST) + 3) + "|")
    zrows = []
    for tag, src, out in [("E2 (332 cycles)", "E2Z_zero", "E2Z_baselines"),
                          ("E2L (1320 cycles)", "E2LZ_zero", "E2LZ_baselines")]:
        for cond in ("tasks", "notask"):
            d = CSV / out / f"{cond}_s0"
            build_folder(CSV / src / f"{cond}_s0", d, lambda j: (j.order < 120).to_numpy())
            lab = pd.read_csv(d / "labels.csv")
            for f in sorted(d.glob("baseline__*.csv")):
                r = pd.read_csv(f).merge(lab[["cycle_id", "order", "label"]], on="cycle_id")
                assert (r.label == 0).all()
                zrows.append(dict(stream=tag, condition=cond, detector=r.detector[0], strategy=r.strategy[0],
                                  seed=int(r.seed[0]), fa_per_1000_oos=1000 * r.alarm[r.order >= 120].mean(),
                                  fa_per_1000_cal=1000 * r.alarm[r.order < 120].mean()))
    z = pd.DataFrame(zrows)
    z.to_csv(MET / "baselines_zero_drift_per_run.csv", index=False)
    for (tag, cond, det), g in z.groupby(["stream", "condition", "detector"], sort=False):
        cells = [fmt(*M.mean_ci95(g[g.strategy == st].fa_per_1000_oos), 0) for st in ZERO_ST]
        print(f"| {tag} | {cond} | {det} | " + " | ".join(cells) + " |")

    import run_e3
    for src, gv2 in [("E3_nist", "E3_guardv2_nist"), ("E3_nist_notemp", "E3_guardv2_nist_notemp")]:
        out = src.replace("E3_", "E3_baselines_")
        build_folder(CSV / src, CSV / out, lambda j: (j.in_train_condition == 1).to_numpy())
        lab = pd.read_csv(CSV / out / "labels.csv")
        rows, pcs = [], []
        for f in sorted((CSV / out).glob("baseline__*.csv")):
            run = pd.read_csv(f)
            key = dict(detector=run.detector[0], strategy=run.strategy[0], seed=int(run.seed[0]))
            row, pc = run_e3.run_metrics(run, lab)
            rows.append({**key, **row})
            for k, v in key.items():
                pc.insert(0, k, v)
            pcs.append(pc)
        pr = pd.DataFrame(rows)
        pr.to_csv(MET / f"{out}_per_run.csv", index=False)
        pd.concat(pcs, ignore_index=True).to_csv(MET / f"{out}_per_condition.csv", index=False)
        run_e3.summarise(pr).to_csv(MET / f"{out}_summary.csv", index=False)
        old = pd.read_csv(MET / f"{src}_per_run.csv")
        fa = [c for c in pr.columns if c.startswith("fa_")] + ["alarms", "n"]
        ok, worst = same(pr[pr.strategy == "frozen"], old[old.strategy == "frozen"],
                         ["detector", "strategy", "seed"], fa)
        ok_all &= ok
        print(f"\n## {src}: -> results/csv/{out}; plain-frozen reproduction vs results/metrics/{src}_per_run.csv: "
              f"{'IDENTICAL' if ok else 'DIFFERENT'} (max abs diff {worst:.1e})")
        comp = pd.concat([pr, old[old.strategy.isin(COMPARE)], pd.read_csv(MET / f"{gv2}_per_run.csv")],
                         ignore_index=True)
        s = run_e3.summarise(comp)
        s.to_csv(MET / f"baselines_comparison_{src}.csv", index=False)
        print("| det | strategy | FA/1000 all | train cond (rep 3) | changed cond | changed rep 1 | changed rep 3 |")
        print("|---|---|---|---|---|---|---|")
        for _, r in _ord(s).iterrows():
            print(f"| {r.detector} | {r.strategy} | " + " | ".join(
                fmt(r[c], r[c + "_ci"], 0) for c in ["fa_per_1000", "fa_per_1000_train_cond", "fa_per_1000_shifted",
                                                     "fa_per_1000_shifted_rep1", "fa_per_1000_shifted_rep3"]) + " |")
    print(f"\nALL PLAIN-FROZEN ROWS REPRODUCED: {ok_all}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
