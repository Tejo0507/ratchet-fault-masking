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
from ratchet_s_eval import runs

SEEDS = range(10)


def collect(exp: str, recover_at=None) -> pd.DataFrame:
    parts = [runs(f"{exp}/seed{k}", recover_at) for k in SEEDS if (CSV / exp / f"seed{k}").exists()]
    return pd.concat(parts, ignore_index=True)


def med_ci(v, B=5000, rng=np.random.default_rng(0)):
    v = np.asarray(v, float)
    v = np.where(np.isnan(v), np.inf, v)
    m = np.median(v)
    bs = np.median(rng.choice(v, (B, len(v))), axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    f = lambda x: "miss" if np.isinf(x) else f"{x:.0f}"
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def table(r: pd.DataFrame, keys) -> pd.DataFrame:
    g = r.groupby(keys + ["mode"])
    return pd.DataFrame({"detected": g.detected.sum().astype(int),
                         "pre_runs": g.pre_alarms.apply(lambda v: int((v > 0).sum())),
                         "median_delay [95% CI]": g.delay.apply(med_ci)}).unstack("mode")


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    r = collect("E2LFR")
    r.to_csv(MET / "E2LFR_per_run.csv", index=False)
    print("E2LFR ramps on 10 independent healthy streams")
    print(table(r, ["cond", "slope"]).to_string())
    z = collect("E2LFRZ")
    print("\nE2LFRZ slope 0: streams with any alarm (of 20)")
    print(z.assign(any=z.alarms > 0).groupby("mode")["any"].sum().astype(int).to_string())

    one = r[r["mode"] == "oneway"]
    zo = z[z["mode"] == "oneway"]
    q1 = one.detected.sum() >= 78 and (one.pre_alarms > 0).sum() <= 4 and (zo.alarms == 0).sum() >= 18
    print(f"\nQ1: RATCHET detected {int(one.detected.sum())}/80, pre-onset runs {int((one.pre_alarms > 0).sum())}, "
          f"slope-0 clean {int((zo.alarms == 0).sum())}/20 -> {ok(q1)}")
    sy = r[(r["mode"] == "symmetric") & (r.cond == "notask") & (r.slope <= 0.0002)]
    miss = sy.groupby("slope").detected.apply(lambda v: int((v == 0).sum()))
    print(f"Q2: symmetric misses per slowest no-task slope: {miss.to_dict()} -> {ok(bool((miss >= 8).all()))}")

    e7 = pd.concat([collect("E7R_dip1").assign(dip=1), collect("E7R_dip2").assign(dip=2)])
    e7.to_csv(MET / "E7R_per_run.csv", index=False)
    print("\nE7R dip then wear, 10 independent streams per cell")
    print(table(e7, ["dip", "cond", "slope"]).to_string())
    nt = e7[e7.cond == "notask"]
    piv = nt.pivot_table(index=["dip", "slope", "seed"], columns="mode", values="delay")
    med = piv.groupby(level=[0, 1]).median()
    q3a = bool((med.oneway < med.frozen).all())
    diff = (piv.frozen.fillna(1e9) - piv.oneway.fillna(1e9)).to_numpy()
    p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
    print(f"Q3: RATCHET median < frozen in all 4 no-task cells: {q3a}; Wilcoxon one-sided p = {p:.2e} "
          f"(n = {len(diff)}) -> {ok(q3a and p < 0.05)}")
    pd_ = r[r["mode"] == "oneway_db"]
    zd = z[z["mode"] == "oneway_db"]
    rm = r.groupby(["cond", "slope", "mode"]).delay.median().unstack("mode")
    p4 = pd_.detected.sum() == 80 and (pd_.pre_alarms > 0).sum() <= 4 and (zd.alarms == 0).sum() >= 18 and \
        bool((rm.oneway_db <= 1.25 * rm.oneway).all())
    p5 = bool(((nt[nt["mode"] == "oneway_db"].groupby(["dip", "slope"]).detected.sum() == 10)
               & (med.oneway_db < med.frozen)).all())
    print(f"Q4: RATCHET-D P4 on replicated -> {ok(p4)}; P5 on replicated -> {ok(p5)}")

    rc = collect("E7R_dip2_recover", recover_at=600)
    print("\nE7R harmless return: streams with an alarm after / before the return (of 10)")
    print(rc.groupby(["cond", "mode"]).agg(after=("alarms_after_return", lambda v: int((v > 0).sum())),
                                           before=("alarms_before_return", lambda v: int((v > 0).sum())))
          .unstack("mode").to_string())


if __name__ == "__main__":
    main()
