from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
sys.path.insert(0, str(REPO / "scripts"))
from e4t_eval import evaluate as kuka_phys
from e13_eval import phys
from replicated_eval import collect, med_ci
from run_score_owa import SEEDS, SOURCES, calib_mask

MODES = ["ratchet2", "oneway", "frozen", "symmetric"]


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def inf(v):
    return np.where(np.isnan(np.asarray(v, float)), np.inf, np.asarray(v, float))


def scores(modes=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    modes = MODES[:3] if modes is None else modes
    lab = pd.read_csv(CSV / "E1f1_mid" / "labels.csv")
    l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
    first1 = int(np.flatnonzero(l1)[0])
    me = []
    for src, (exp, pat, det) in SOURCES["E1f1"].items():
        for seed in SEEDS:
            al_own = pd.read_csv(CSV / exp / pat.format(seed=0 if det else seed)).alarm.to_numpy().astype(bool)
            for m in ["own_threshold"] + list(modes):
                al = al_own if m == "own_threshold" else pd.read_csv(
                    CSV / "E1f1_scoreowa" / f"sowa__{src}__{m}__seed{seed}.csv").alarm.to_numpy().astype(bool)
                hit = np.flatnonzero(al & l1)
                me.append(dict(detector=src, mode=m, seed=seed, fa=1000 * al[l0].mean(), detected=int(len(hit) > 0),
                               delay=float(hit[0] - first1) if len(hit) else np.nan))
    lk = pd.read_csv(CSV / "E4_kuka" / "labels.csv")
    cal = calib_mask(lk.task_id.to_numpy())
    healthy = (lk.phase == "healthy").to_numpy() & ~cal
    leak = (lk.phase == "leak").to_numpy()
    t_leak = lk.loc[leak, "time_key"].min()
    after = (lk.time_key >= t_leak).to_numpy()
    ku = []
    for src in SOURCES["E4"]:
        for seed in SEEDS:
            for m in modes:
                al = pd.read_csv(CSV / "E4_scoreowa" / f"sowa__{src}__{m}__seed{seed}.csv").alarm.to_numpy().astype(bool)
                post = np.flatnonzero(al & after)
                ku.append(dict(detector=src, mode=m, seed=seed, fa=1000 * al[healthy].mean(),
                               detected=int(al[leak].any()),
                               delay_h=float(lk.time_key.iloc[post[0]] - t_leak) if len(post) else np.nan))
    return pd.DataFrame(me), pd.DataFrame(ku)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 230)

    ramps = collect("E2LFR")
    zero = collect("E2LFRZ")
    dip = collect("E7R_dip2")
    rec = collect("E7R_dip2_recover", recover_at=600)
    bump = collect("E8_bump6")
    for name, r in (("E2LFR", ramps), ("E7R_dip2", dip), ("E8_bump6", bump)):
        r = r[r["mode"].isin(MODES)]
        g = r.groupby(["cond", "slope", "mode"])
        t = pd.DataFrame({"det": g.detected.sum().astype(int), "n": g.size(),
                          "median [95% CI]": g.delay.apply(med_ci)}).unstack("mode")
        print(f"\n{name}: detected / runs and median delay [95% CI]")
        print(t.to_string())
    for name, r in (("E2LFRZ slope 0", zero), ("E7R_dip2_recover (harmless return)", rec)):
        r = r[r["mode"].isin(MODES)]
        print(f"\n{name}: streams with any alarm")
        print(r.assign(a=r.alarms > 0).groupby(["cond", "mode"]).a.sum().astype(int).unstack("mode").to_string())

    me, ku = scores()
    me.to_csv(MET / "E14_scores_e1f1.csv", index=False)
    ku.to_csv(MET / "E14_scores_kuka.csv", index=False)
    gm = me.groupby(["detector", "mode"]).agg(fa=("fa", "mean"), det=("detected", "sum"),
                                              delay=("delay", lambda v: float(np.median(inf(v))))).unstack("mode")
    print("\nME-AD family 1 detector scores: FA/1000, detected seeds, median delay")
    print(gm.round(2).to_string())
    gk = ku.groupby(["detector", "mode"]).agg(fa=("fa", "mean"), det=("detected", "sum"),
                                              delay_h=("delay_h", "mean")).unstack("mode")
    print("\nKUKA detector scores")
    print(gk.round(2).to_string())

    kp = kuka_phys("E4_kuka_owa")
    kp = kp[kp["mode"].isin(MODES)]
    print("\nKUKA physics")
    print(kp.groupby("mode").agg(fa=("fa_per_1000", "mean"), det=("leak_alarms", lambda v: int((v > 0).sum())),
                                 delay_h=("delay_h", "mean")).round(2).to_string())
    f1 = phys("E1f1_owa_repro", "E1f1_mid")
    f1p = phys("E12_meadf1_peer", "E1f1_mid")
    f2 = phys("E13_meadf2_owa", "E1f2_mid")
    for name, r in (("ME-AD family 1 physics", pd.concat([f1, f1p])), ("ME-AD family 2 physics", f2)):
        print(f"\n{name}")
        print(r.groupby("mode").agg(fa=("fa_per_1000", "mean"), det=("detected", "sum"), delay=("delay", "median"),
                                    final_rate=("final_alarm_rate", "mean")).round(3).to_string())

    loc = pd.concat([collect(f"E12_local_j{j}").assign(joint=j) for j in range(1, 7)])
    ret = collect("E12_return", recover_at=600)
    print("\nRATCHET-2P: local wear (60 runs) and harmless return (10 streams)")
    print(loc.groupby("mode").agg(det=("detected", "sum"), delay=("delay", "median")).to_string())
    print(ret.assign(a=ret.alarms > 0).groupby("mode").a.sum().astype(int).to_string())

    def sel(r, m):
        return r[r["mode"] == m]

    v2r = sel(ramps, "ratchet2")
    kp2 = sel(kp, "ratchet2")
    f1v2 = sel(f1, "ratchet2")
    me2 = sel(me, "ratchet2")
    ku2 = sel(ku, "ratchet2")
    r1 = (v2r.detected.sum() == len(v2r) == 80 and sel(dip, "ratchet2").detected.all()
          and sel(bump, "ratchet2").detected.all() and (kp2.leak_alarms > 0).sum() == 5
          and ku2.detected.sum() == 10 and f1v2.detected.sum() == 5 and me2.detected.sum() == 45)
    print(f"\nR1: ramps {int(v2r.detected.sum())}/{len(v2r)}, dip {int(sel(dip, 'ratchet2').detected.sum())}/"
          f"{len(sel(dip, 'ratchet2'))}, bump {int(sel(bump, 'ratchet2').detected.sum())}/{len(sel(bump, 'ratchet2'))}, "
          f"KUKA phys {(kp2.leak_alarms > 0).sum()}/5, KUKA scores {int(ku2.detected.sum())}/10, "
          f"ME-AD phys {int(f1v2.detected.sum())}/5, ME-AD scores {int(me2.detected.sum())}/45 -> {ok(r1)}")
    nt = ramps[(ramps.cond == "notask") & ramps["mode"].isin(["ratchet2", "oneway"])]
    pv = nt.pivot_table(index=["slope", "seed"], columns="mode", values="delay")
    d1, d2 = inf(pv.oneway), inf(pv.ratchet2)
    diff = np.minimum(d1, 1e9) - np.minimum(d2, 1e9)
    p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
    r2 = np.median(d2) <= np.median(d1) and p < 0.05
    print(f"R2: no-task ramps median delay v2 {np.median(d2):.0f} vs v1 {np.median(d1):.0f}, Wilcoxon p = {p:.2g} -> {ok(r2)}")
    md = me.groupby(["detector", "mode"]).delay.apply(lambda v: float(np.median(inf(v)))).unstack("mode")
    n3 = int((md.ratchet2 <= md.frozen).sum())
    n3v1 = int((md.oneway <= md.frozen).sum())
    print(f"R3: ME-AD scores, v2 median delay <= frozen's for {n3}/9 (v1 {n3v1}/9) -> {ok(n3 >= 7)}")
    mf = me.groupby(["detector", "mode"]).fa.mean().unstack("mode")
    n4 = int((mf.ratchet2 <= mf.oneway).sum())
    print(f"R4: ME-AD scores, v2 FA <= v1's for {n4}/9 -> {ok(n4 >= 6)}")
    v1k = sel(kp, "oneway").delay_h.mean()
    r5 = (kp2.leak_alarms > 0).sum() == 5 and kp2.fa_per_1000.mean() <= 2.5 and kp2.delay_h.mean() <= v1k
    print(f"R5: KUKA physics v2 {(kp2.leak_alarms > 0).sum()}/5, FA {kp2.fa_per_1000.mean():.2f}, delay "
          f"{kp2.delay_h.mean():.1f} h vs v1 {v1k:.1f} h -> {ok(r5)}")
    z2 = sel(zero, "ratchet2")
    nz = int((z2.alarms > 0).sum())
    print(f"R6: slope-0 streams with a v2 alarm: {nz}/{len(z2)} -> {ok(nz <= 2)}")
    cells = []
    for r in (dip[dip.cond == "notask"], bump):
        mdd = r[r["mode"].isin(["ratchet2", "frozen"])].groupby(["cond", "slope", "mode"]).delay.apply(
            lambda v: float(np.median(inf(v)))).unstack("mode")
        cells += list(mdd.ratchet2 < mdd.frozen)
    r7 = len(cells) >= 4 and all(cells)
    print(f"R7: v2 faster than frozen in {sum(cells)}/{len(cells)} dip/excursion cells -> {ok(r7)}")
    f2v2 = sel(f2, "ratchet2")
    r8 = f2v2.detected.sum() == 5
    print(f"R8: family 2, v2 detects {int(f2v2.detected.sum())}/5 -> {ok(r8)}")
    n_sec = sum([r2, n3 >= 7, n4 >= 6, r5, r7, r8])
    main_ = r1 and nz <= 2 and n_sec >= 4
    print(f"\nDecision: R1 {r1}, R6 {nz <= 2}, secondary {n_sec}/6 -> "
          f"{'RATCHET-2 becomes the main method' if main_ else 'RATCHET-2 is reported as a variant'}")


if __name__ == "__main__":
    main()
