from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.oneway import OneWayMonitor

SPAN, SYM, BETA, NBOOT, BLOCK = 25, 100, 0.05, 200, 10
A, ASYM = 2 / (SPAN + 1), 2 / (SYM + 1)
SM_SD = np.sqrt(A / (2 - A))
LAG_SM = (1 - A) / A
LAG_SYM = (1 - ASYM) / ASYM
MODES = ("frozen", "oneway", "symmetric")
ONSET = 200
R = 300


def run_vec(z, mode, thr, sym_span=SYM):
    asym = 2 / (sym_span + 1)
    Rn, n = z.shape
    sm = np.zeros(Rn); ref = np.zeros(Rn); sym = np.zeros(Rn)
    score = np.empty((Rn, n))
    for i in range(n):
        sm = (1 - A) * sm + A * z[:, i]
        if mode == "oneway":
            ref = np.minimum(ref, sm)
        elif mode == "symmetric":
            sym = (1 - asym) * sym + asym * sm
            ref = sym
        score[:, i] = (sm - ref) / SM_SD
    hit = score > thr
    first = np.where(hit.any(1), hit.argmax(1), -1)
    return score, first


def boot_streams(cal, n, seed=0):
    c = np.asarray(cal, float).ravel()
    pool = (c - c.mean()) / (c.std() + 1e-9)
    rng = np.random.default_rng(seed)
    L = len(pool)
    out = np.empty((NBOOT, n))
    for b in range(NBOOT):
        parts, tot = [], 0
        while tot < n:
            s = rng.integers(0, max(1, L - BLOCK + 1))
            parts.append(pool[s:s + BLOCK]); tot += len(parts[-1])
        out[b] = np.concatenate(parts)[:n]
    return out


def thresholds(horizon, cal=None, modes=MODES, seed=0):
    if cal is None:
        cal = np.random.default_rng(99).normal(0, 1, 300)
    zb = boot_streams(cal, horizon, seed)
    return {m: float(np.quantile(run_vec(zb, m, np.inf)[0].max(1), 1 - BETA)) for m in modes}


def ramp(n, s, onset=ONSET):
    k = np.arange(n) - onset
    return np.where(k > 0, s * k, 0.0)


def check_engine():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 800) + ramp(800, 0.01)
    cal = rng.normal(0, 1, 300)
    mine = thresholds(800, cal)
    for m in MODES:
        mon = OneWayMonitor(mode=m, seed=0, rearm=False).fit(cal[:, None], np.zeros(300, int), 800)
        assert abs(mon.threshold - mine[m]) < 1e-9, (m, mon.threshold, mine[m])
        mon.mu = {0: np.zeros(1)}; mon.sd = {0: np.ones(1)}
        s1, _ = mon.run(x[:, None], np.zeros(800, int))
        s2, _ = run_vec(x[None], m, np.inf)
        assert np.allclose(s1, s2[0]), m
    print("engine check: vectorised copy == OneWayMonitor (scores and bootstrap thresholds, 3 modes)")


def part_ab(rng, out):
    n = ONSET + 2000
    thr = thresholds(n)
    print(f"\n(a)/(b) horizon {n} (onset {ONSET}); thresholds h: " + ", ".join(f"{k} {v:.2f}" for k, v in thr.items()))
    print(f"sigma_eff/sigma = {SM_SD:.3f}, smoothing lag {LAG_SM:.1f}, symmetric memory L = {LAG_SYM:.1f}")
    print("\n(a) steady-state visible drift (smoothed - reference, in sigma), mean over last 500 cycles, 100 replicates")
    print(f"{'sym_span':>8} {'L':>6} {'s':>7} {'measured':>9} {'s*L':>7}")
    for sp in (50, 100, 200):
        L = (1 - 2 / (sp + 1)) / (2 / (sp + 1))
        for s in (0.001, 0.01):
            z = rng.normal(0, 1, (100, n)) + ramp(n, s)
            sc, _ = run_vec(z, "symmetric", np.inf, sym_span=sp)
            print(f"{sp:>8} {L:>6.1f} {s:>7.3f} {(sc[:, -500:] * SM_SD).mean():>9.4f} {s * L:>7.4f}")
    s_star = thr["symmetric"] * SM_SD / LAG_SYM
    print(f"deterministic symmetric boundary s* = h*sigma_eff/L = {thr['symmetric']:.2f}*{SM_SD:.3f}/{LAG_SYM:.1f} = {s_star:.4f} sigma/cycle")
    zh = rng.normal(0, 1, (2000, n))
    sch, _ = run_vec(zh, "symmetric", np.inf)
    mpost = sch[:, ONSET + 2 * int(LAG_SYM):].max(1)
    sm = np.zeros(2000); mn = np.zeros(2000)
    for i in range(ONSET):
        sm = (1 - A) * sm + A * zh[:, i]; mn = np.minimum(mn, sm)
    depth = float(-mn.mean())
    print(f"mean depth of the running minimum at onset (noise drawdown): {depth:.3f} sigma = {depth / SM_SD:.2f} sigma_eff")
    slopes = np.array([0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.04])
    res = {m: [] for m in thr}
    pred_sym = []
    print(f"\n(a)/(b) detection within 2000 cycles after onset (R={R}); pred = model")
    print(f"{'s':>7} {'delta/h':>7} | missed: frozen oneway symm (pred symm) | median delay: frozen oneway symm"
          f" | det. bound frozen oneway")
    for s in slopes:
        z = rng.normal(0, 1, (R, n)) + ramp(n, s)
        mi, de = [], []
        for m in thr:
            _, f = run_vec(z, m, thr[m])
            det = f >= ONSET
            mi.append(1 - det.mean())
            de.append(np.median(f[det] - ONSET) if det.any() else np.nan)
            res[m].append((s, mi[-1], de[-1]))
        delta = s * LAG_SYM / SM_SD
        ps = float((mpost < thr["symmetric"] - delta).mean())
        pred_sym.append(ps)
        pf = LAG_SM + thr["frozen"] * SM_SD / s
        po = LAG_SM + (thr["oneway"] * SM_SD - depth) / s
        print(f"{s:>7.4f} {delta / thr['symmetric']:>7.2f} | {mi[0]:13.2f} {mi[1]:6.2f} {mi[2]:5.2f} ({ps:4.2f})       |"
              f" {de[0]:13.0f} {de[1]:6.0f} {de[2]:5.0f} | {pf:16.0f} {po:6.0f}")
    out["ab"] = (slopes, res, s_star, thr, pred_sym, depth)


def ar1(rng, Rn, n, phi):
    e = rng.normal(0, 1, (Rn, n)) * np.sqrt(1 - phi ** 2)
    x = np.empty((Rn, n)); x[:, 0] = rng.normal(0, 1, Rn)
    for i in range(1, n):
        x[:, i] = phi * x[:, i - 1] + e[:, i]
    return x


def fa_rate(cal, streams, thr):
    z = (streams - cal.mean()) / cal.std()
    return [float((run_vec(z, m, thr[m])[1] >= 0).mean()) for m in MODES]


def part_c(rng, out):
    n, ncal_sets, per = 1000, 40, 50
    print(f"\n(c) false alarms: fraction of healthy streams (length {n}) with ANY alarm; beta = {BETA}")
    print(f"{'healthy stream':<58} frozen  oneway  symmetric")
    rows = []

    def avg_over_cals(gen, ncal):
        acc = []
        for j in range(ncal_sets):
            cal = gen(np.random.default_rng(1000 + j), 1, ncal)[0]
            thr = thresholds(n, cal, seed=j)
            acc.append(fa_rate(cal, gen(rng, per, n), thr))
        return list(np.mean(acc, 0))

    cal = rng.normal(0, 1, 300)
    thr = thresholds(n, cal)
    zb = boot_streams(cal, n, seed=12345) * cal.std() + cal.mean()
    rows.append(("block bootstrap of the calibration sample itself", fa_rate(cal, zb, thr)))
    iid = lambda g, r, m: g.normal(0, 1, (r, m))
    rows.append(("iid N(0,1), fresh process, n_cal=300 (40 cal sets)", avg_over_cals(iid, 300)))
    rows.append(("iid N(0,1), fresh process, n_cal=3000 (40 cal sets)", avg_over_cals(iid, 3000)))
    rows.append(("AR(1) phi=0.5, n_cal=3000 (40 cal sets)", avg_over_cals(lambda g, r, m: ar1(g, r, m, 0.5), 3000)))
    rows.append(("AR(1) phi=0.98 slow wander, n_cal=3000 (40 cal sets)",
                 avg_over_cals(lambda g, r, m: ar1(g, r, m, 0.98), 3000)))
    for lab, fa in rows:
        print(f"{lab:<58} {fa[0]:6.2f} {fa[1]:7.2f} {fa[2]:9.2f}")
    se = 1 / np.sqrt(300)
    print(f"  calibration-mean error with n_cal=300: sd {se:.3f} sigma = {se / SM_SD:.2f} sigma_eff")
    cal = rng.normal(0, 1, 3000)
    thr = thresholds(n, cal)
    print("benign upward excursion (raised-cosine bump, width 200 cycles, at cycle 400), iid noise, n_cal=3000:")
    bumps = (0.25, 0.5, 1.0, 2.0)
    bump_fa = []
    k = np.arange(n)
    for b in bumps:
        bump = np.where((k >= 400) & (k < 600), b * 0.5 * (1 - np.cos(2 * np.pi * (k - 400) / 200)), 0.0)
        fa = fa_rate(cal, rng.normal(0, 1, (R, n)) + bump, thr)
        bump_fa.append(fa)
        print(f"  height {b:4.2f} sigma ({b / SM_SD:4.1f} sigma_eff){'':<26} {fa[0]:6.2f} {fa[1]:7.2f} {fa[2]:9.2f}")
    print("  thresholds h*sigma_eff (sigma): " + ", ".join(f"{m} {thr[m] * SM_SD:.2f}" for m in MODES))
    out["c"] = (rows, bumps, bump_fa)


def part_d(rng, out):
    n, D, s = 1600, 3.0, 0.005
    k = np.arange(n)
    dip = -np.clip((k - 200) / 200, 0, 1) * D
    rise = np.where(k >= 600, s * (k - 600), 0.0)
    scen = {"recovery": (dip + np.minimum(rise, D), 0.0 * k),
            "wear": (dip, rise)}
    t_cross = int(600 + D / s)
    thr = thresholds(n, rng.normal(0, 1, 3000))
    noise = rng.normal(0, 1, (R, n))
    print(f"\n(d) dip {D} sigma, then rise at {s} sigma/cycle from cycle 600; observed paths identical until cycle {t_cross}")
    print(f"{'scenario':<10} {'detector':<24} P(alarm in [600,{t_cross}))  P(alarm >= 600)  median first alarm")
    res = {}
    for name, (benign, wear) in scen.items():
        x = noise + benign + wear
        for lab, z, m in [(m, x, m) for m in MODES] + [("oneway, dip explained", x - benign, "oneway")]:
            _, f = run_vec(z, m, thr[m])
            early = ((f >= 600) & (f < t_cross)).mean()
            a = f >= 600
            med = np.median(f[a]) if a.any() else np.nan
            res[(name, lab)] = (early, a.mean(), med)
            print(f"{name:<10} {lab:<24} {early:22.2f}  {a.mean():15.2f}  {med:8.0f}")
    out["d"] = (k, scen, t_cross, res)


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    slopes, res, s_star, thr, pred_sym, _ = out["ab"]
    for m, c in (("frozen", "k"), ("oneway", "C0"), ("symmetric", "C3")):
        ax[0].semilogx(slopes, [r[1] for r in res[m]], "o-", color=c, label=m)
        ax[1].loglog(slopes, [r[2] for r in res[m]], "o-", color=c, label=m)
    ax[0].semilogx(slopes, pred_sym, "--", color="C3", label="symmetric, model")
    ax[0].axvline(s_star, ls=":", color="C3", label="s* = h sigma_eff / L")
    ax[0].set(xlabel="ramp slope (sigma/cycle)", ylabel="missed fraction (2000 cycles)", title="(a) symmetric masks, one-way does not")
    ax[0].legend(fontsize=7)
    pf = LAG_SM + thr["frozen"] * SM_SD / slopes
    ax[1].loglog(slopes, pf, "k:", label="frozen bound: lag + h sigma_eff / s")
    ax[1].set(xlabel="ramp slope (sigma/cycle)", ylabel="median delay (cycles)", title="(b) delay ~ 1/s")
    ax[1].legend(fontsize=7)
    k, scen, tc, _ = out["d"]
    ax[2].plot(k, sum(scen["wear"]), color="C3", label="wear from the dip bottom")
    ax[2].plot(k, sum(scen["recovery"]), "--", color="C2", label="benign recovery")
    ax[2].axvline(tc, ls=":", color="grey")
    ax[2].axhline(0, color="grey", lw=0.5)
    ax[2].set(xlabel="cycle", ylabel="indicator mean (sigma)", title="(d) identical until the pre-dip level")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"figure -> {path.relative_to(REPO)}")


def voraus_calibration():
    sys.path.insert(0, str(REPO / "scripts"))
    import run_e2
    import run_owa_voraus as rov
    from fmask.oneway import fit_nuisance_gains, robot_dissipation_indicators
    from fmask.stream import load_dataset
    run_e2.SHAPE = "friction"
    base = load_dataset("voraus")
    sp = rov.specs(base.channel_names)
    gains = fit_nuisance_gains(base.train, sp)
    fit = list(base.train) + list(base.calib)
    h_fit = robot_dissipation_indicators(fit, sp, gains)
    sign = np.sign(np.nanmean(h_fit, 0)); sign[sign == 0] = 1
    h_fit = h_fit * sign
    t_fit = np.array([c.task_id for c in fit])
    sd = np.nanstd(h_fit, 0)
    for cond in ("notask", "tasks"):
        for hz in (None, 1200):
            d0 = run_e2.make_stream(base, cond, 0.0, horizon=hz)
            t = np.array([c.task_id for c in d0.stream])
            thr = {m: OneWayMonitor(mode=m, seed=0).fit(h_fit, t_fit, len(t), t).threshold for m in MODES}
            print(f"{cond:6} horizon {hz or 212:>4}: n={len(t)} thresholds " + ", ".join(f"{k} {v:.2f}" for k, v in thr.items()))
        s = 0.002
        d0, d1 = run_e2.make_stream(base, cond, 0.0), run_e2.make_stream(base, cond, s)
        h0 = robot_dissipation_indicators(d0.stream, sp, gains) * sign
        h1 = robot_dissipation_indicators(d1.stream, sp, gains) * sign
        k = np.array([c.order for c in d1.stream]) - run_e2.ONSET
        m = k > 0
        g = np.nanmedian((h1[m] - h0[m]) / sd / (s * k[m, None]), 0)
        print(f"{cond:6} gain g_j (indicator sd per unit drift [training std]), joints 1-6: " + " ".join(f"{x:.1f}" for x in g))
        hn = (h0 - np.nanmean(h_fit, 0)) / sd
        print(f"{cond:6} healthy stream indicator sd (calib-standardised), joints 1-6: " + " ".join(f"{x:.2f}" for x in np.nanstd(hn, 0)))


V_GAIN = 31.7
V_THR = {("notask", 212): dict(frozen=7.15, oneway=10.88, symmetric=5.81),
         ("notask", 1200): dict(frozen=7.60, oneway=13.00, symmetric=6.50),
         ("tasks", 212): dict(frozen=8.50, oneway=9.88, symmetric=6.27),
         ("tasks", 1200): dict(frozen=10.25, oneway=12.05, symmetric=6.54)}
E2LF_SLOPES = (0.002, 0.0005, 0.0002, 0.0001)


def e2lf_prediction():
    import pandas as pd
    e2f = pd.read_csv(REPO / "results" / "metrics" / "E2F_ramp_per_run.csv")
    H = 1200
    print("OWA (cells: predicted missed of 3 / delay)")
    for cond in ("notask", "tasks"):
        ntask = 1 if cond == "notask" else 3
        for mode in ("frozen", "oneway", "symmetric"):
            thr_s, thr_l = V_THR[(cond, 212)][mode], V_THR[(cond, H)][mode]
            cells = []
            if mode in ("frozen", "oneway"):
                g = e2f[(e2f.method == "owa") & (e2f.strategy == mode) & (e2f.condition == cond)
                        & e2f.slope.isin([0.001, 0.002, 0.005])]
                C = float(np.median((g.detection_delay - LAG_SM) * g.slope)) * thr_l / thr_s
                for s in E2LF_SLOPES:
                    d = LAG_SM + C / s
                    cells.append(f"{0 if d <= H else 3} / {d:.0f}")
                print(f"{cond:6} {mode:9} C={C:.4f}: " + " | ".join(cells))
            else:
                for s in E2LF_SLOPES:
                    need = thr_l * SM_SD / (V_GAIN * ntask * s)
                    ratio = LAG_SYM / need
                    if ratio > 1:
                        u = -LAG_SYM * np.log(1 - need / LAG_SYM)
                        cells.append(f"d/h={ratio:.2f}: 0 / {ntask * (LAG_SM + u):.0f}")
                    else:
                        cells.append(f"d/h={ratio:.2f}: noise-assisted")
                print(f"{cond:6} {mode:9}: " + " | ".join(cells))
    print("\nAE (drift at detection D = median s*delay over E2F detecting runs, s in 0.002-0.01)")
    for cond in ("notask", "tasks"):
        for st in ("frozen", "guard"):
            g = e2f[(e2f.method == "core") & (e2f.strategy == st) & (e2f.condition == cond)
                    & e2f.slope.isin([0.002, 0.005, 0.01]) & (e2f.missed == 0)]
            D = float(np.median(g.detection_delay * g.slope))
            chance = []
            if st == "frozen":
                for seed in (0, 1, 2):
                    z = pd.read_csv(REPO / "results" / "csv" / "E2LZ_zero" / f"{cond}_s0" / f"core__ae__frozen__seed{seed}.csv")
                    a = np.where(z.alarm.values[120:] > 0)[0]
                    chance.append(int(a[0]) if len(a) else 10 ** 6)
            cells = []
            for s in E2LF_SLOPES:
                dd = D / s
                if chance:
                    d = [min(dd, c) for c in chance]
                    cells.append(f"{sum(x > H for x in d)} / {np.mean(d):.0f}")
                else:
                    cells.append(f"{3 if dd > H else 0} / {dd:.0f}")
            print(f"{cond:6} {st:7} D={D:.3f} chance-alarm delays {chance}: " + " | ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voraus", action="store_true")
    ap.add_argument("--e2lf-prediction", action="store_true")
    a = ap.parse_args()
    if a.e2lf_prediction:
        e2lf_prediction()
        return
    if a.voraus:
        voraus_calibration()
        return
    check_engine()
    rng = np.random.default_rng(2026)
    out = {}
    part_ab(rng, out)
    part_c(rng, out)
    part_d(rng, out)
    figure(out, REPO / "notes" / "owa_theory.png")


if __name__ == "__main__":
    main()
