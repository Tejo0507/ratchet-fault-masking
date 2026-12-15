from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import CSV, MET, phys
from e14_eval import inf, ok
from e14_sweep_eval import point_a as score_point_a
from e17_eval import point_a as phys_point_a
from e29_eval import VOR, X, collect
from replicated_eval import SEEDS


def sweep(exp, lab, base):
    r = phys(exp, lab)
    r["c"] = r["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
    r["base"] = base
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    same = tot = 0
    for exp in VOR:
        for k in SEEDS:
            for d in sorted((CSV / f"E32_{exp}" / f"seed{k}").glob("*_s*")):
                a = pd.read_csv(CSV / f"E29_{exp}" / f"seed{k}" / d.name / f"owa__phys__{X}__seed{k}.csv")
                b = pd.read_csv(d / f"owa__phys__{X}__seed{k}.csv")
                tot += 1
                same += int((a.alarm.to_numpy() == b.alarm.to_numpy()).all())
    d0 = same == tot
    print(f"D0 floor idle on voraus: identical alarm series in {same}/{tot} runs -> {ok(d0)}")

    ramps, dip, bump = (collect(f"E32_{x}") for x in ("E2LFR", "E7R_dip2", "E8_bump6"))
    loc = pd.concat([collect(f"E32_E12_local_j{j}") for j in range(1, 7)])
    zero, ret = collect("E32_E2LFRZ"), collect("E32_E12_return", recover_at=600)
    sw = {f: sweep(f"E32_meadf{f[1]}_sweep", lab, "fz3") for f, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid"))}
    old = {f: sweep(f"E29_meadf{f[1]}_sweep", lab, "ra") for f, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid"))}
    f1, f2 = (sw[f][sw[f].c == 1.0] for f in ("f1", "f2"))
    o1, o2 = (old[f][old[f].c == 1.0] for f in ("f1", "f2"))

    det = {"ramps": (ramps, 80), "dip": (dip, 40), "bump": (bump, 40), "local": (loc, 60), "f1": (f1, 5), "f2": (f2, 5)}
    d1 = all(int(r.detected.sum()) == n for r, n in det.values())
    print("D1 no masking: " + ", ".join(f"{k} {int(r.detected.sum())}/{n}" for k, (r, n) in det.items()) + f" -> {ok(d1)}")
    fa1, fa2 = f1.fa_per_1000.mean(), f2.fa_per_1000.mean()
    d2, d3 = fa1 <= 15.5, fa2 <= 6.09
    print(f"D2 f1 FA (not held out): {fa1:.2f} vs limit 15.5 (E29 {o1.fa_per_1000.mean():.2f}) -> {ok(d2)}")
    print(f"D3 f2 FA (held out): {fa2:.2f} vs E29 {o2.fa_per_1000.mean():.2f} -> {ok(d3)}")
    m1, m2 = float(f1.delay.median()), float(f2.delay.median())
    d4 = m1 <= 1.1 * 18 and m2 <= 1.1 * 70
    print(f"D4 delay at c = 1: f1 {m1:g} (E29 18), f2 {m2:g} (E29 70) -> {ok(d4)}")
    print(f"   slope 0 streams with an alarm {int((zero.alarms > 0).sum())}/{len(zero)}; harmless return "
          f"{int((ret.alarms > 0).sum())}/{len(ret)}")

    d5, out = {}, []
    for fam, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid")):
        r0 = phys(f"E17_meadf{fam[1]}_sweep", lab)
        r0["c"] = r0["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
        r0["base"] = r0["mode"].str.replace(r"_c[\d.]+$", "", regex=True)
        A = phys_point_a(pd.concat([r0[r0.base == "frozen"], sw[fam]]), "fz3").assign(family=fam)
        out.append(A)
        md, mf = float(np.median(inf(A.delay))), float(np.median(inf(A.frozen_delay)))
        d5[fam] = A.det.sum() == 5 and md <= mf
        print(f"D5 {fam} at frozen's FA: delay {md:g} vs frozen {mf:g}, matched {int(A.matched.sum())}/5, "
              f"c {list(A.c)} -> {ok(d5[fam])}")
    pd.concat(out).to_csv(MET / "E32_matched_phys.csv", index=False)

    s = pd.concat([pd.read_csv(MET / f) for f in ("E11_sweep.csv", "E14_sweep.csv", "E29_sweep.csv", "E32_sweep.csv")])
    _, s3 = score_point_a(s, "ratchet2_ra_fz3")
    _, s29 = score_point_a(s, "ratchet2_ra")
    s3["e29_delay"] = s29.delay
    print("\nD6 scores at point A (3-sigma floor vs frozen; E29 for reference)")
    print(s3.to_string())
    e = s3.loc["E1f1"]
    print(f"   ME-AD no slower than frozen: {int((e.delay <= e.frozen_delay).sum())}/9; "
          f"KUKA AE {s3.loc[('E4', 'ae'), 'delay']} h vs frozen {s3.loc[('E4', 'ae'), 'frozen_delay']} h")

    adopted = d0 and d1 and d2 and d4 and d5["f1"] and d5["f2"]
    print(f"\nDecision: D0 {d0}, D1 {d1}, D2 {d2}, D4 {d4}, D5 {d5['f1'] and d5['f2']} -> "
          f"{'the 3-sigma floor becomes part of RATCHET-2X' if adopted else 'the 3-sigma floor is an ablation'}")


if __name__ == "__main__":
    main()
