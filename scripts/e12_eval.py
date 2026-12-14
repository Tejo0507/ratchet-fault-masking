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
from meadf1_phys_eval import evaluate as meadf1
from replicated_eval import collect, med_ci

J = range(1, 7)


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def inf(v):
    return np.where(np.isnan(np.asarray(v, float)), np.inf, v)


def nist(exp: str) -> pd.DataFrame:
    rows = []
    for f in sorted((CSV / exp).glob("owa__phys__*__seed*.csv")):
        x = pd.read_csv(f)
        rows.append(dict(exp=exp, mode=x.strategy.iloc[0], seed=int(x.seed.iloc[0]),
                         fa_per_1000=1000 * x.alarm.mean()))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    parts = []
    for j in J:
        parts.append(collect(f"E12_local_j{j}").assign(exp="local", joint=j))
        parts.append(collect(f"E12_dipwear_j{j}").assign(exp="dipwear", joint=j))
    parts += [collect("E12_zero").assign(exp="zero", joint=0),
              collect("E12_return", recover_at=600).assign(exp="return", joint=0),
              collect("E12_return_jit", recover_at=600).assign(exp="return_jit", joint=0),
              collect("E12_global").assign(exp="global", joint=0)]
    r = pd.concat(parts, ignore_index=True)
    r.to_csv(MET / "E12_per_run.csv", index=False)

    for e in ("local", "dipwear", "global"):
        x = r[r.exp == e]
        print(f"\n{e}: detected / runs, median delay [95% CI], runs with a pre-onset alarm")
        g = x.groupby("mode")
        print(pd.DataFrame({"detected": g.detected.sum().astype(int), "runs": g.size(),
                            "median delay": g.delay.apply(med_ci),
                            "pre_runs": g.pre_alarms.apply(lambda v: int((v > 0).sum()))}).to_string())
        if e != "global":
            print(x.pivot_table(index="joint", columns="mode", values="delay", aggfunc="median").to_string())
    for e in ("zero", "return", "return_jit"):
        x = r[r.exp == e]
        print(f"\n{e}: streams with any alarm (of 10)")
        print(x.assign(a=x.alarms > 0).groupby("mode").a.sum().astype(int).to_string())

    def sel(e, m):
        return r[(r.exp == e) & (r["mode"] == m)]

    lp, lr = sel("local", "oneway_peer"), sel("local", "oneway")
    ratio = np.median(inf(lp.delay)) / np.median(inf(lr.delay))
    print(f"\nP1: P detects {int(lp.detected.sum())}/60 local-wear runs; pooled median delay ratio P/R = {ratio:.2f} "
          f"-> {ok(lp.detected.sum() >= 54 and ratio <= 1.3)}")
    nret = int((sel('return', 'oneway_peer').alarms > 0).sum())
    print(f"P2: P alarms in {nret}/10 harmless-return streams -> {ok(nret <= 2)}")
    jp, jr = (int((sel('return_jit', m).alarms > 0).sum()) for m in ("oneway_peer", "oneway"))
    print(f"P3: jittered return, streams with alarms: P {jp}, R {jr} -> {ok(jp < jr)}")
    dw = r[r.exp == "dipwear"].pivot_table(index=["joint", "seed"], columns="mode", values="delay")
    dp, dr = inf(dw.oneway_peer), inf(dw.oneway)
    diff = np.where(np.isinf(dr) & np.isinf(dp), 0.0, np.minimum(dr, 1e9) - np.minimum(dp, 1e9))
    p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
    print(f"P4: dip then local wear, median delay P {np.median(dp):.0f} vs R {np.median(dr):.0f}, "
          f"Wilcoxon p = {p:.2g} -> {ok(np.median(dp) < np.median(dr) and p < 0.05)}")
    nz = int((sel('zero', 'oneway_peer').alarms > 0).sum())
    print(f"P5: P alarms in {nz}/10 slope-0 streams -> {ok(nz <= 2)}")
    gm = int((sel('global', 'oneway_peer').detected == 0).sum())
    print(f"L1: P misses all-joint wear in {gm}/10 streams (predicted >= 8) -> {ok(gm >= 8)}")

    me = pd.concat([meadf1("E1f1_owa_repro"), meadf1("E12_meadf1_peer")])
    me = me[me["mode"].isin(["oneway", "frozen", "oneway_peer"])]
    print("\nME-AD family 1 physics indicators")
    print(me.groupby("mode").agg(fa=("fa_per_1000", "mean"), detected=("detected", "sum"),
                                 delay=("delay", "median"), slow=("slow_alarm_rate", "mean")).round(3).to_string())
    mp, mr = me[me["mode"] == "oneway_peer"], me[me["mode"] == "oneway"]
    print(f"P6: P detects ME-AD wear in {int(mp.detected.sum())}/5 seeds -> {ok(mp.detected.sum() == 5)}")
    print(f"P7: ME-AD FA/1000 P {mp.fa_per_1000.mean():.2f} vs R {mr.fa_per_1000.mean():.2f} "
          f"-> {ok(mp.fa_per_1000.mean() < mr.fa_per_1000.mean())}")
    ni = pd.concat([nist("E3_owa_nist"), nist("E12_nist_peer")])
    ni = ni[ni["mode"].isin(["oneway", "frozen", "oneway_peer", "frozen_peer"])]
    print("\nNIST UR5 (harmless changes only): FA per 1000 cycles")
    print(ni.groupby(["exp", "mode"]).fa_per_1000.agg(["mean", "min", "max"]).round(2).to_string())
    np_, nr = (ni[(ni.exp == e) & (ni["mode"] == m)].fa_per_1000.mean()
               for e, m in (("E12_nist_peer", "oneway_peer"), ("E3_owa_nist", "oneway")))
    print(f"P8: NIST FA/1000 P {np_:.2f} vs R {nr:.2f} -> {ok(np_ <= nr)}")


if __name__ == "__main__":
    main()
