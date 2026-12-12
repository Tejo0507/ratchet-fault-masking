from __future__ import annotations

import argparse
import os
import sys
import time
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from fmask.strategies.guard_v2 import GuardV2Strategy as G, trend_e

OUT = REPO / "results" / "guarantee_check"
CACHE = OUT / "cache"
TUNE_CACHE = REPO / "results" / "tuning_guardv2" / "cache"
KB = 20
LAM = 1.0
CS = [1e2, 1e3, 1e4, 1e5]
DELTA = 0.1
SEED = 20261212
SYN_REPS, SYN_T, SYN_WORKERS, SYN_BLOCK = 1000, 1_000_000, 4, 2000
MC_N = 2_000_000
ONSET, HORIZON = 120, 212


def irwin_hall_cdf(x: Fraction, n: int) -> Fraction:
    s = Fraction(0)
    for k in range(int(x) + 1):
        s += (-1) ** k * comb(n, k) * (x - k) ** n
    return s / factorial(n)


def simes_b(n: int, delta: float, k: int | None = None) -> np.ndarray:
    k = k or n // 2
    den = np.prod([n - j for j in range(k)], dtype=float)
    b = np.empty(n)
    for i in range(1, n + 1):
        num = np.prod([i - j for j in range(k)], dtype=float) if i >= k else 0.0
        b[n - i] = 1.0 - delta ** (1.0 / k) * (num / den) ** (1.0 / k)
    return b


def band_prob(b: np.ndarray) -> float:
    from scipy.stats import binom
    n = len(b)
    dist = np.zeros(n + 1)
    dist[0] = 1.0
    prev = 0.0
    for i in range(n):
        q = (b[i] - prev) / (1.0 - prev) if prev < 1 else 0.0
        new = np.zeros(n + 1)
        for j in np.flatnonzero(dist):
            r = n - j
            new[j:j + r + 1] += dist[j] * binom.pmf(np.arange(r + 1), r, min(max(q, 0.0), 1.0))
        new[:i + 1] = 0.0
        dist, prev = new, b[i]
    return float(dist.sum())


def shift_a(n: int, delta: float, N: int = MC_N, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    k = np.arange(1, n + 2)
    js = np.arange(0, (n + 1) // 2 + 2)
    W = np.minimum(1.0, (k[None] + js[:, None]) / (n + 1))
    astar, chunk = [], 100_000
    for _ in range(max(1, N // chunk)):
        D = rng.gamma(1.0, size=(chunk, n + 1))
        D /= D.sum(1, keepdims=True)
        F = D @ W.T
        ok = F >= 0.5
        assert ok[:, -1].all()
        j = ok.argmax(1)
        a = np.zeros(chunk)
        pos = j > 0
        f0, f1 = F[pos, j[pos] - 1], F[pos, j[pos]]
        a[pos] = (j[pos] - 1 + (0.5 - f0) / (f1 - f0)) / (n + 1)
        astar.append(a)
    return float(np.quantile(np.concatenate(astar), 1 - delta))


def hmap(variant: str, delta_bag: float, n: int = KB) -> np.ndarray:
    grid = np.arange(0, n + 2) / (n + 1)
    if variant == "fixed":
        return grid
    if variant == "ccv_simes":
        return np.concatenate([[0.0], simes_b(n, delta_bag), [1.0]])
    if variant == "ccv_shift":
        h = np.minimum(1.0, grid + _shift_cached(n, delta_bag))
        h[0] = 0.0
        return h
    raise ValueError(variant)


_SHIFT = {}


def _shift_cached(n, d):
    key = (n, round(d, 10))
    if key not in _SHIFT:
        _SHIFT[key] = shift_a(n, d, MC_N if n == KB else MC_N // 10)
    return _SHIFT[key]


def cond_mean_e(bags_sorted: np.ndarray, h: np.ndarray, lam: float = LAM) -> np.ndarray:
    n = bags_sorted.shape[1]
    B = np.concatenate([np.zeros((len(bags_sorted), 1)), bags_sorted, np.ones((len(bags_sorted), 1))], 1)
    w = np.diff(B, axis=1)
    k = n - np.arange(n + 1) + 1
    return (w * trend_e(h[k], lam)[None]).sum(1)


def theory():
    n = KB
    rows = {}
    rows["marg_Ee_fixed"] = float(np.mean(trend_e(np.arange(1, n + 2) / (n + 1), LAM)))
    rows["P_bad_bag_fixed"] = float(irwin_hall_cdf(Fraction(19, 2), n))
    rows["max_e_fixed"] = float(trend_e(1 / (n + 1), LAM))
    cost = []
    for nn in (20, 50, 100, 200):
        for d in (0.1, 0.0333333333, 0.0125):
            b = simes_b(nn, d)
            a = _shift_cached(nn, d)
            cost.append(dict(Kb=nn, delta_bag=round(d, 4), simes_b1=b[0], simes_cover=band_prob(b),
                             simes_n_ones=int((b >= 1).sum()), simes_max_e=trend_e(b[0], LAM),
                             simes_marg_Ee=float(np.mean(trend_e(np.concatenate([b, [1.0]]), LAM))),
                             shift_a=a, shift_max_e=trend_e(min(1, 1 / (nn + 1) + a), LAM),
                             shift_marg_Ee=float(np.mean(trend_e(np.minimum(1, np.arange(1, nn + 2) / (nn + 1) + a), LAM))),
                             fixed_min_p=1 / (nn + 1), fixed_max_e=trend_e(1 / (nn + 1), LAM)))
    return rows, pd.DataFrame(cost)


VARIANTS_SYN = ["fixed", "ccv_simes", "ccv_shift", "grow"]


class SR:

    def __init__(self, cs, reps):
        self.c = np.asarray(cs, float)[:, None]
        self.R = np.zeros((len(cs), reps))
        self.alarms = np.zeros((len(cs), reps), np.int64)
        self.first = np.zeros((len(cs), reps), np.int64)
        self.t = 0

    def run(self, E):
        for e in E:
            self.t += 1
            self.R = (self.R + 1.0) * e[None]
            a = self.R >= self.c
            if a.any():
                self.alarms += a
                self.first[(self.first == 0) & a] = self.t
                self.R[a] = 0.0


def p_fixed_index(bags_sorted, m):
    return 1 + (bags_sorted[None] > m[:, :, None]).sum(-1)


def syn_worker(args):
    wid, reps, T, hs = args
    rng = np.random.default_rng([SEED, wid])
    bags = np.sort(rng.random((reps, KB)), 1)
    sr = {v: SR(CS, reps) for v in VARIANTS_SYN}
    grng = np.random.default_rng([SEED, wid, 1])
    for t0 in range(0, T, SYN_BLOCK):
        B = min(SYN_BLOCK, T - t0)
        k = p_fixed_index(bags, rng.random((B, reps)))
        for v, h in hs.items():
            sr[v].run(trend_e(h[k], LAM))
        nt = KB + np.arange(t0 + 1, t0 + B + 1)[:, None]
        pg = (np.floor(grng.random((B, reps)) * nt) + 1) / nt
        sr["grow"].run(trend_e(pg, LAM))
    out = []
    for v in VARIANTS_SYN:
        ce = cond_mean_e(bags, hs[v]) if v in hs else np.full(reps, np.nan)
        for ci, c in enumerate(CS):
            for r in range(reps):
                out.append(dict(variant=v, c=c, worker=wid, rep=r, T=T, alarms=int(sr[v].alarms[ci, r]),
                                first=int(sr[v].first[ci, r]), cond_mean_e=ce[r]))
    return out


def validate_against_library(n_reps=3, T=20000):
    rng = np.random.default_rng([SEED, 999])
    for r in range(n_reps):
        x = rng.random(KB + T)
        p_lib = G.pvalues_from_signal(x, np.zeros(len(x), bool), [0] * len(x), KB, "fixed")[KB:]
        k = p_fixed_index(np.sort(x[:KB])[None], x[KB:][:, None])[:, 0]
        assert np.array_equal(p_lib, k / (KB + 1)), "p mismatch"
        for c in (1e2, 1e3):
            _, al_lib = G.edetect(np.concatenate([np.full(KB, np.nan), p_lib]), [0] * len(x),
                                  (LAM,), (), c, True)
            sr = SR([c], 1)
            sr.run(trend_e(k / (KB + 1), LAM)[:, None])
            assert al_lib.sum() == sr.alarms[0, 0], (al_lib.sum(), sr.alarms[0, 0])
            first = np.flatnonzero(al_lib)
            assert (first[0] - KB + 1 if len(first) else 0) == sr.first[0, 0]
    return True


def synthetic():
    from concurrent.futures import ProcessPoolExecutor
    per = SYN_REPS // SYN_WORKERS
    hs = {v: hmap(v, DELTA) for v in ("fixed", "ccv_simes", "ccv_shift")}
    with ProcessPoolExecutor(SYN_WORKERS) as ex:
        rows = [r for part in ex.map(syn_worker, [(w, per, SYN_T, hs) for w in range(SYN_WORKERS)]) for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "synthetic_runs.csv", index=False)
    return df


def summarize_syn(df):
    out = []
    for (v, c), g in df.groupby(["variant", "c"], sort=False):
        T = g["T"].iloc[0]
        cyc = len(g) * T
        al = g.alarms.sum()
        fst = np.where(g["first"] > 0, g["first"], T)
        r = dict(variant=v, c=c, runs=len(g), cycles=cyc, alarms=int(al),
                 alarms_per_c=al * c / cyc, cycles_per_alarm=(cyc / al) if al else np.inf,
                 frac_first_le_c=float(((g["first"] > 0) & (g["first"] <= c)).mean()),
                 median_first=float(np.median(fst)), frac_no_alarm=float((g["first"] == 0).mean()))
        if v != "grow":
            bad = g.cond_mean_e > 1
            r["frac_bad_bags"] = float(bad.mean())
            r["alarms_per_c_good"] = g.alarms[~bad].sum() * c / (int((~bad).sum()) * T) if (~bad).any() else np.nan
            r["alarms_per_c_bad"] = g.alarms[bad].sum() * c / (int(bad.sum()) * T) if bad.any() else np.nan
            r["frac_runs_exceed_T_over_c"] = float((g.alarms > T / c).mean())
        out.append(r)
    return pd.DataFrame(out)


def cache_voraus_job(job):
    name, cond, horizon, det, seed = job
    out = CACHE / f"{name}__{det}__seed{seed}.npz"
    if out.exists():
        return f"exists {out.name}"
    os.environ.setdefault("FMASK_DEVICE", "cpu")
    import torch
    torch.set_num_threads(1)
    import run_e2
    from fmask.stream import detector_factory, load_dataset
    t0 = time.time()
    base = load_dataset("voraus")
    data = run_e2.make_stream(base, cond, 0.0, horizon=horizon)
    st = G(detector_factory(det, data))
    st.fit(data.train, data.calib, seed)
    segs = st._segments(data.stream)
    m, hold = st._signal(data.stream, segs)
    lab = np.array([c.label for c in data.stream])
    assert (lab == 0).all()
    np.savez(out, m=m, hold=hold, task=np.array([c.task_id for c in data.stream]), label=lab)
    return f"cached {out.name} ({time.time() - t0:.0f}s)"


def voraus_jobs():
    return [(f"vor_{L}_{cond}", cond, hz, det, k) for L, hz in (("E2", None), ("E2L", 1200))
            for cond in ("tasks", "notask") for det in ("ae", "iforest") for k in range(5)]


def ensure_voraus_cache():
    from concurrent.futures import ProcessPoolExecutor
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [j for j in voraus_jobs() if not (CACHE / f"{j[0]}__{j[3]}__seed{j[4]}.npz").exists()]
    if todo:
        with ProcessPoolExecutor(4) as ex:
            for msg in ex.map(cache_voraus_job, todo):
                print(msg, flush=True)


def load_real():
    sets = {}
    for f in sorted(TUNE_CACHE.glob("mead_f1_healthy__ae__seed*.npz")):
        sets.setdefault("ME-AD f1 healthy (ae)", []).append((f.stem, dict(np.load(f))))
    for j in voraus_jobs():
        f = CACHE / f"{j[0]}__{j[3]}__seed{j[4]}.npz"
        sets.setdefault(f"voraus {j[0][4:]} ({j[3]})", []).append((f.stem, dict(np.load(f))))
    return sets


def adjusted_p(d, variant):
    p = G.pvalues_from_signal(d["m"], d["hold"], d["task"].tolist(), KB, "fixed")
    if variant == "fixed":
        return p
    if variant == "grow":
        return G.pvalues_from_signal(d["m"], d["hold"], d["task"].tolist(), KB, "grow")
    J = len(np.unique(d["task"]))
    h = hmap(variant, DELTA / J)
    out = p.copy()
    ok = ~np.isnan(p)
    out[ok] = h[np.rint(p[ok] * (KB + 1)).astype(int)]
    return out


def real_fa(sets):
    rows = []
    for sname, runs in sets.items():
        for stem, d in runs:
            for v in ("fixed", "ccv_simes", "ccv_shift", "grow"):
                p = adjusted_p(d, v)
                mon = ~np.isnan(p)
                for c in CS + [1e6]:
                    _, al = G.edetect(p, d["task"].tolist(), (LAM,), (), c, True)
                    idx = np.flatnonzero(al[mon])
                    rows.append(dict(set=sname, run=stem, variant=v, c=c, monitored=int(mon.sum()),
                                     alarms=int(al.sum()), first=int(idx[0] + 1) if len(idx) else 0,
                                     fa_per_1000=1000 * al.sum() / mon.sum()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "real_runs.csv", index=False)
    return df


def summarize_real(df):
    g = df.groupby(["set", "variant", "c"], sort=False)
    s = g.agg(runs=("run", "size"), monitored=("monitored", "sum"), alarms=("alarms", "sum"),
              runs_with_alarm=("alarms", lambda a: int((a > 0).sum())),
              max_fa_per_1000=("fa_per_1000", "max")).reset_index()
    s["alarms_per_c"] = s.alarms * s.c / s.monitored
    s["bound_fa_per_1000"] = 1000 / s.c
    s["bound_alarms"] = s.monitored / s.c
    s["fa_per_1000"] = 1000 * s.alarms / s.monitored
    return s


def exch_diag(sets):
    from scipy.stats import kendalltau
    rows = []
    for sname, runs in sets.items():
        for stem, d in runs:
            p = G.pvalues_from_signal(d["m"], d["hold"], d["task"].tolist(), KB, "fixed")
            for t in np.unique(d["task"]):
                sel = (d["task"] == t) & ~d["hold"]
                x = d["m"][sel]
                if len(x) < KB + 10:
                    continue
                pt = p[(d["task"] == t) & ~np.isnan(p)]
                tau, pv = kendalltau(np.arange(len(x)), x)
                xc = x - x.mean()
                rho1 = float((xc[1:] * xc[:-1]).sum() / (xc * xc).sum())
                rows.append(dict(set=sname, run=stem, task=int(t), n=len(x), rho1=rho1, tau=tau, tau_p=pv,
                                 mean_p=pt.mean(), frac_pmin=float(np.mean(pt <= 1 / (KB + 1) + 1e-12)),
                                 mean_e=float(np.mean(trend_e(pt, LAM)))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exchangeability_per_task.csv", index=False)
    s = df.groupby("set", sort=False).agg(tasks=("n", "size"), median_n=("n", "median"),
                                          median_rho1=("rho1", "median"), frac_trend_p05=("tau_p", lambda v: float((v < 0.05).mean())),
                                          median_abs_tau=("tau", lambda v: float(np.median(np.abs(v)))),
                                          mean_p=("mean_p", "mean"), frac_pmin=("frac_pmin", "mean"),
                                          mean_e=("mean_e", "mean"), frac_tasks_mean_e_gt1=("mean_e", lambda v: float((v > 1).mean())))
    return s.reset_index()


def syn_exch_reference(n_tasks=200, n=1500):
    from scipy.stats import kendalltau
    rng = np.random.default_rng([SEED, 7])
    r, f = [], []
    for _ in range(n_tasks):
        x = rng.standard_normal(n)
        xc = x - x.mean()
        r.append((xc[1:] * xc[:-1]).sum() / (xc * xc).sum())
        f.append(kendalltau(np.arange(n), x)[1] < 0.05)
    return float(np.median(r)), float(np.mean(f))


def delay_cost():
    from fmask.metrics import run_metrics
    rows = []
    for f in sorted(TUNE_CACHE.glob("*.npz")):
        name, det, seed = f.stem.split("__")
        if name.startswith("mead"):
            continue
        d = dict(np.load(f))
        for v in ("fixed", "ccv_simes", "ccv_shift"):
            p = adjusted_p(d, v)
            score, alarm = G.edetect(p, d["task"].tolist(), (LAM,), (), 1e5, True)
            df = pd.DataFrame(dict(order=np.arange(len(p)), label=d["label"], alarm=alarm, score=score))
            mt = run_metrics(df, onset=ONSET)
            cond, slope = name.rsplit("_s", 1)
            rows.append(dict(cond=cond, slope=float(slope), det=det, seed=int(seed[4:]), variant=v,
                             delay=mt["detection_delay"], missed=mt["missed"],
                             fa=mt["false_alarms_per_1000_ref"], auroc=mt["auroc"],
                             delay_h=HORIZON if mt["missed"] == 1 else mt["detection_delay"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "delay_runs.csv", index=False)
    return df


def figure(syn_s, real_s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    cols = {"fixed": "C3", "ccv_simes": "C0", "ccv_shift": "C2", "grow": "C7"}
    lab = {"fixed": "fixed bag (frozen guard_v2)", "ccv_simes": "calib.-conditional (Simes)",
           "ccv_shift": "calib.-conditional (shift)", "grow": "growing bag"}
    xs = np.array([1e2, 1e3, 1e4, 1e5, 1e6])

    def draw(ax, s, title, marker="o", ls="-", label=True):
        for v, g in s.groupby("variant", sort=False):
            g = g.sort_values("c")
            y = np.where(g.alarms > 0, g.monitored / g.alarms.clip(lower=1), np.nan)
            ax.plot(g.c, y, marker=marker, ls=ls, color=cols[v], label=lab[v] if label else None)
            z = g[g.alarms == 0]
            ax.scatter(z.c, z.monitored, marker="^", color=cols[v], facecolors="none")
        ax.plot(xs, xs, "k--", lw=1, label="bound ARL = c" if label else None)
        ax.set(xscale="log", yscale="log", xlabel="threshold c", ylabel="cycles per false alarm", title=title)

    s = syn_s.rename(columns={"cycles": "monitored"})
    draw(axs[0], s, "synthetic i.i.d. scores (1000 runs x 1e6 cycles)")
    axs[0].legend(fontsize=7, loc="upper left")
    me = real_s[real_s.set.str.startswith("ME-AD")]
    draw(axs[1], me, "ME-AD f1 healthy, AE, 5 seeds pooled")
    axs[1].text(0.02, 0.97, "open triangle: no alarm, plotted at\ntotal monitored cycles (lower bound)",
                transform=axs[1].transAxes, va="top", fontsize=7)
    fig.tight_layout()
    fig.savefig(REPO / "notes" / "guard_v2_guarantee.png", dpi=300)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-synthetic", action="store_true", help="reuse results/guarantee_check/synthetic_runs.csv")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
    t0 = time.time()

    print("== 0. library equivalence check:", validate_against_library())
    rows, cost = theory()
    print("\n== 1. theory (Kb = 20, lam = 1)")
    for k, v in rows.items():
        print(f"  {k} = {v:.6f}")
    print(cost.round(4).to_string(index=False))
    cost.to_csv(OUT / "theory_cost.csv", index=False)
    print("  Simes b (Kb=20, delta=0.1):", np.round(simes_b(KB, DELTA), 3).tolist())

    print("\n== 2. synthetic i.i.d. (reps %d, T %d, delta %.2f)" % (SYN_REPS, SYN_T, DELTA))
    syn = pd.read_csv(OUT / "synthetic_runs.csv") if a.skip_synthetic else synthetic()
    syn_s = summarize_syn(syn)
    syn_s.to_csv(OUT / "synthetic_summary.csv", index=False)
    print(syn_s.round(4).to_string(index=False))
    print("  MC s.e. of shift coverage at delta=0.1: %.1e; s.e. of bad-bag fraction over %d runs: %.3f"
          % (np.sqrt(DELTA * (1 - DELTA) / MC_N), SYN_REPS, np.sqrt(DELTA * (1 - DELTA) / SYN_REPS)))

    print("\n== 3. real healthy streams")
    ensure_voraus_cache()
    sets = load_real()
    fa = real_fa(sets)
    rs = summarize_real(fa)
    rs.to_csv(OUT / "real_summary.csv", index=False)
    print(rs.round(3).to_string(index=False))
    me = fa[(fa.set.str.startswith("ME-AD")) & (fa.variant == "fixed") & (fa.c == 1e5)]
    print("  ME-AD fixed c=1e5 per seed FA/1000:", me.fa_per_1000.round(3).tolist())

    print("\n== 4. exchangeability diagnostics (per task, monitored anchor scores)")
    ex = exch_diag(sets)
    ex.to_csv(OUT / "exchangeability_summary.csv", index=False)
    print(ex.round(3).to_string(index=False))
    r1, ft = syn_exch_reference()
    print(f"  iid N(0,1) reference (200 tasks x 1500): median rho1 {r1:.3f}, frac trend p<0.05 {ft:.3f}")

    print("\n== 5. delay cost on voraus E2 ramps (c = 1e5; cached anchor signals)")
    dl = delay_cost()
    ds = dl.groupby(["variant"], sort=False).agg(max_fa=("fa", "max"), delay_h=("delay_h", "mean"),
                                                 missed=("missed", "sum"), auroc=("auroc", "mean")).reset_index()
    ds["delay_vs_fixed"] = ds.delay_h / ds.delay_h.iloc[0]
    print(ds.round(3).to_string(index=False))
    dt =dl[(dl.det == "ae") & (dl.cond == "tasks")].pivot_table(index="variant", columns="slope", values="delay_h",
                                                                aggfunc="mean", sort=False)
    print("  AE, tasks, mean delay (miss = 212) per slope:\n" + dt.round(1).to_string())
    dm = dl.pivot_table(index="variant", columns="slope", values="missed", aggfunc="sum", sort=False)
    print("  missed runs (of 20 per slope: 2 cond x 2 det x 5 seeds):\n" + dm.to_string())
    ds.to_csv(OUT / "delay_summary.csv", index=False)

    figure(syn_s, rs)
    print(f"\nfigure notes/guard_v2_guarantee.png; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
