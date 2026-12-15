from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import CSV, MET, phys
from e14_eval import inf, ok
from e14_sweep_eval import point_a as score_point_a
from e17_eval import point_a as phys_point_a
from replicated_eval import SEEDS
from ratchet_s_eval import runs

X = "ratchet2_aug"
VOR = ["E2LFR", "E2LFRZ", "E7R_dip2", "E8_bump6", "E12_return"] + [f"E12_local_j{j}" for j in range(1, 7)]
REF = {"notask ramps": 172.5, "all ramps": 190.0, "dip": 196.0, "bump": 173.5, "local": 149.5, "f1": 18.0, "f2": 70.0}


def collect(exp, recover_at=None):
    return pd.concat([runs(f"{exp}/seed{k}", recover_at).assign(stream=k) for k in SEEDS
                      if (CSV / exp / f"seed{k}").exists()], ignore_index=True)


def same_until_first_alarm(fa, fb):
    a, b = pd.read_csv(fa), pd.read_csv(fb)
    ia, ib = np.flatnonzero(a.alarm), np.flatnonzero(b.alarm)
    end = min(ia[0] if len(ia) else len(a) - 1, ib[0] if len(ib) else len(b) - 1) + 1
    return bool(np.allclose(a.score[:end], b.score[:end]) and (a.alarm[:end] == b.alarm[:end]).all()
                and (len(ia) > 0) == (len(ib) > 0) and (not len(ia) or ia[0] == ib[0]))


def a0_check():
    pairs = []
    for exp in VOR:
        for k in SEEDS:
            for d in sorted((CSV / f"E29_{exp}" / f"seed{k}").glob("*_s*")):
                pairs.append((CSV / exp / f"seed{k}" / d.name / f"owa__phys__{X}__seed{k}.csv",
                              d / f"owa__phys__{X}__seed{k}.csv"))
    for old, new in (("E1f1_owa_repro", "E29_meadf1_sweep"), ("E13_meadf2_owa", "E29_meadf2_sweep")):
        for s in range(5):
            pairs.append((CSV / old / f"owa__phys__{X}__seed{s}.csv", CSV / new / f"owa__phys__{X}_c1__seed{s}.csv"))
    res = [same_until_first_alarm(a, b) for a, b in pairs]
    return sum(res), len(res)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    n_same, n_all = a0_check()
    a0 = n_same == n_all
    print(f"A0 construction: identical up to the first alarm in {n_same}/{n_all} runs -> {ok(a0)}")

    ramps, zero, dip, bump = (collect(f"E29_{x}") for x in ("E2LFR", "E2LFRZ", "E7R_dip2", "E8_bump6"))
    loc = pd.concat([collect(f"E29_E12_local_j{j}") for j in range(1, 7)])
    ret = collect("E29_E12_return", recover_at=600)
    sw = {}
    for fam, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid")):
        r = phys(f"E29_meadf{fam[1]}_sweep", lab)
        r["c"] = r["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
        r["base"] = "ratchet2_aug_ra"
        sw[fam] = r
    f1, f2 = (sw[f][sw[f].c == 1.0] for f in ("f1", "f2"))

    det = {"ramps": (ramps, 80), "dip": (dip, 40), "bump": (bump, 40), "local": (loc, 60), "f1": (f1, 5), "f2": (f2, 5)}
    a1 = all(int(r.detected.sum()) == n for r, n in det.values())
    print("A1 no masking: " + ", ".join(f"{k} {int(r.detected.sum())}/{n}" for k, (r, n) in det.items()) + f" -> {ok(a1)}")
    fa1, fa2 = f1.fa_per_1000.mean(), f2.fa_per_1000.mean()
    print(f"A2 ME-AD f1 FA (not held out): {fa1:.2f} vs limit 22.0 (RATCHET-2X 31.4) -> {ok(fa1 <= 22.0)}")
    print(f"A3 ME-AD f2 FA (held out): {fa2:.2f} vs RATCHET-2X 5.99 -> {ok(fa2 < 5.99)}")
    med = lambda r: float(np.median(inf(r.delay)))
    got = {"notask ramps": med(ramps[ramps.cond == "notask"]), "all ramps": med(ramps), "dip": med(dip),
           "bump": med(bump), "local": med(loc), "f1": float(f1.delay.median()), "f2": float(f2.delay.median())}
    a4 = all(got[k] <= 1.1 * REF[k] for k in REF)
    print("A4 speed: " + ", ".join(f"{k} {got[k]:g} (X {REF[k]:g})" for k in REF) + f" -> {ok(a4)}")
    nz = int((zero.alarms > 0).sum())
    print(f"A5 slope 0: {nz}/{len(zero)} -> {ok(nz <= 2)}")
    print(f"   harmless return, streams with an alarm: {int((ret.alarms > 0).sum())}/{len(ret)}; "
          f"alarms per stream {ret.alarms.mean():.1f}")

    a6, A6 = {}, []
    e17 = {"f1": 65.0, "f2": 194.0}
    for fam, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid")):
        r0 = phys(f"E17_meadf{fam[1]}_sweep", lab)
        r0["c"] = r0["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
        r0["base"] = r0["mode"].str.replace(r"_c[\d.]+$", "", regex=True)
        r = pd.concat([r0[r0.base == "frozen"], sw[fam]])
        A = phys_point_a(r, "ratchet2_aug_ra").assign(family=fam)
        A6.append(A)
        md = float(np.median(inf(A.delay)))
        a6[fam] = A.det.sum() == 5 and md <= e17[fam]
        print(f"A6 {fam} at frozen's FA: delay {md:g} (frozen {float(np.median(inf(A.frozen_delay))):g}, "
              f"RATCHET-2X E17 {e17[fam]:g}), matched {int(A.matched.sum())}/5, c {list(A.c)} -> {ok(a6[fam])}")
    pd.concat(A6).to_csv(MET / "E29_matched_phys.csv", index=False)

    s = pd.concat([pd.read_csv(MET / f) for f in ("E11_sweep.csv", "E14_sweep.csv", "E29_sweep.csv")])
    Ar, sr = score_point_a(s, "ratchet2_ra")
    _, s2 = score_point_a(s, "ratchet2")
    Ar.to_csv(MET / "E29_matched_scores.csv", index=False)
    sr["ratchet2_delay"] = s2.delay
    print("\nScores at point A (full re-arm RATCHET-2 vs frozen; E14 RATCHET-2 for reference)")
    print(sr.to_string())
    e, k = sr.loc["E1f1"], sr.loc["E4"]
    n9 = int((e.delay <= e.frozen_delay).sum())
    ae = k.loc["ae"]
    a7 = n9 >= 6 and ae.delay <= 1.1 * ae.frozen_delay
    print(f"A7 scores: ME-AD {n9}/9 no slower than frozen (R9 needs 6); KUKA AE {ae.delay} h vs frozen "
          f"{ae.frozen_delay} h (R10) -> {ok(a7)}")

    adopted = a0 and a1 and a4 and fa1 <= 22.0
    print(f"\nDecision: A0 {a0}, A1 {a1}, A4 {a4}, A2 {fa1 <= 22.0} -> "
          f"{'full re-arm becomes the re-arm step of RATCHET-2X' if adopted else 'full re-arm is an ablation'}")


if __name__ == "__main__":
    main()
