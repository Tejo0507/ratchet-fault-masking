from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from e13_eval import CSV, MET, phys
from e14_eval import inf
from ratchet_s_eval import runs
from replicated_eval import med_ci

REPO = Path(__file__).resolve().parents[1]
X = "ratchet2_aug"
F = "owa__phys__ratchet2_aug__seed{k}.csv"
J = 6
ROWS: list[dict] = []


def put(section, item, value, source):
    ROWS.append(dict(section=section, item=item, value=value, source=source))


def coll(exp, seeds=range(10), recover_at=None):
    parts = [runs(f"{exp}/seed{k}", recover_at).assign(stream=k) for k in seeds if (CSV / exp / f"seed{k}").exists()]
    return pd.concat(parts, ignore_index=True)


def med(v):
    return float(np.median(inf(v)))


def first_post(folder, k, cell):
    d = CSV / folder / f"seed{k}" / cell
    lab = pd.read_csv(d / "labels.csv")
    onset = int(lab.loc[lab.label == 1, "order"].min())
    x = pd.read_csv(d / F.format(k=k))
    post = np.flatnonzero(x.alarm.to_numpy()[onset:])
    if not len(post):
        return -1, np.nan
    i = onset + post[0]
    return int(x.alarm_col.iloc[i]), float(x.alarm_rate.iloc[i])


def cells(folder, k):
    return sorted(p.name for p in (CSV / folder / f"seed{k}").iterdir() if p.is_dir())


def benchmarks():
    S = "1 benchmarks (10 streams; median delay [95% CI], cycles)"
    spec = [("global ramps, no tasks", "E2LFR", "notask"), ("global ramps, tasks", "E2LFR", "tasks"),
            ("global ramps, all", "E2LFR", None), ("persistent 2-SD dip, then wear", "E7R_dip2", None),
            ("6-SD excursion, then wear", "E8_bump6", None)]
    for name, exp, cond in spec:
        x, o = coll(f"E29_{exp}"), coll(exp)
        fz = o[o["mode"] == "frozen"]
        if cond:
            x, fz = x[x.cond == cond], fz[fz.cond == cond]
        put(S, f"{name}: RATCHET-2X", f"{int(x.detected.sum())}/{len(x)}, {med_ci(x.delay)}", f"E29_{exp}")
        put(S, f"{name}: frozen", f"{int(fz.detected.sum())}/{len(fz)}, {med_ci(fz.delay)}", exp)
    for slope in (0.002, 0.0005, 0.0002, 0.0001):
        for cond in ("notask", "tasks"):
            x = coll(f"E29_E2LFR")
            x = x[(x.cond == cond) & np.isclose(x.slope, slope)]
            fz = coll("E2LFR")
            fz = fz[(fz["mode"] == "frozen") & (fz.cond == cond) & np.isclose(fz.slope, slope)]
            put(S, f"ramp {cond}, slope {slope:g}: RATCHET-2X / frozen", f"{med(x.delay):g} / {med(fz.delay):g}",
                "E29_E2LFR, E2LFR")
    loc = pd.concat([coll(f"E29_E12_local_j{j}") for j in range(1, 7)])
    lo = pd.concat([coll(f"E12_local_j{j}") for j in range(1, 7)])
    put(S, "local wear, one joint (60): RATCHET-2X", f"{int(loc.detected.sum())}/60, {med_ci(loc.delay)}",
        "E29_E12_local_j1-6")
    for m in ("frozen", "ratchet2_peer"):
        r = lo[lo["mode"] == m]
        if len(r):
            put(S, f"local wear: {m}", f"{int(r.detected.sum())}/{len(r)}, {med_ci(r.delay)}", "E12_local_j1-6")
    sets = ["1-2", "3-4", "5-6", "1-2-3", "4-5-6"]
    pw = pd.concat([coll(f"FIN_E20_wear_{s}").assign(set=s) for s in sets])
    for m, name in ((X, "RATCHET-2X"), ("ratchet2", "RATCHET-2"), ("frozen", "frozen")):
        r = pw[pw["mode"] == m]
        put(S, f"wear on 2-3 joints (50): {name}", f"{int(r.detected.sum())}/{len(r)}, {med_ci(r.delay)}",
            "FIN_E20_wear_*")


def healthy():
    S = "2 healthy streams"
    z = coll("E29_E2LFRZ")
    put(S, "slope 0: streams with any alarm", f"{int((z.alarms > 0).sum())}/{len(z)}", "E29_E2LFRZ")
    t1 = n = anyal = 0
    for k in range(10):
        for c in cells("E29_E12_return", k):
            x = pd.read_csv(CSV / "E29_E12_return" / f"seed{k}" / c / F.format(k=k))
            col = x.alarm_col.to_numpy()
            n += 1
            anyal += int((col >= 0).any())
            t1 += int((col >= J).any())
    put(S, "harmless whole-robot dip and return: streams with any alarm", f"{anyal}/{n}", "E29_E12_return")
    put(S, "harmless return: streams with a Tier-1 (joint) alarm", f"{t1}/{n}", "E29_E12_return")


def me_ad():
    S = "3 real ME-AD gearbox wear (5 seeds)"
    for fam, lab in (("1", "E1f1_mid"), ("2", "E1f2_mid")):
        r = phys(f"E29_meadf{fam}_sweep", lab)
        x = r[r["mode"] == f"{X}_c1"]
        f0 = phys(f"E17_meadf{fam}_sweep", lab)
        fz = f0[f0["mode"] == "frozen_c1"]
        put(S, f"f{fam} at default threshold: RATCHET-2X det / delay / FA per 1000",
            f"{int(x.detected.sum())}/5, {x.delay.median():g}, {x.fa_per_1000.mean():.2f}", f"E29_meadf{fam}_sweep (c = 1)")
        put(S, f"f{fam}: frozen det / delay / FA per 1000",
            f"{int(fz.detected.sum())}/5, {fz.delay.median():g}, {fz.fa_per_1000.mean():.2f}", f"E17_meadf{fam}_sweep (c = 1)")
    A = pd.read_csv(MET / "E29_matched_phys.csv")
    for fam, a in A.groupby("family"):
        put(S, f"{fam} at frozen's FA (point A): RATCHET-2X / frozen delay",
            f"{med(a.delay):g} / {med(a.frozen_delay):g} (matched {int(a.matched.sum())}/5, det {int(a.det.sum())}/5)",
            "E29_matched_phys.csv")


def localisation():
    S = "4 localisation and tiers (first alarm after onset)"
    glo = [first_post("E29_E2LFR", k, c)[0] for k in range(10) for c in cells("E29_E2LFR", k)]
    put(S, "global ramps: first alarm on a raw column (Tier 2)", f"{sum(0 <= c < J for c in glo)}/{len(glo)}", "E29_E2LFR")
    ok = peer = tot = 0
    for j in range(1, 7):
        for k in range(10):
            for c in cells(f"E29_E12_local_j{j}", k):
                col = first_post(f"E29_E12_local_j{j}", k, c)[0]
                tot += 1
                ok += int(col >= 0 and col % J == j - 1)
                peer += int(col >= J)
    put(S, "local wear: worn joint named", f"{ok}/{tot}", "E29_E12_local_j1-6")
    put(S, "local wear: first alarm on a peer column (Tier 1)", f"{peer}/{tot}", "E29_E12_local_j1-6")
    ok = tot = 0
    for s in ["1-2", "3-4", "5-6", "1-2-3", "4-5-6"]:
        worn = {int(v) - 1 for v in s.split("-")}
        for k in range(10):
            for c in cells(f"FIN_E20_wear_{s}", k):
                col = first_post(f"FIN_E20_wear_{s}", k, c)[0]
                tot += 1
                ok += int(col >= 0 and col % J in worn)
    put(S, "wear on 2-3 joints: a worn joint named", f"{ok}/{tot}", "FIN_E20_wear_*")
    for fam, lab in (("1", "E1f1_mid"), ("2", "E1f2_mid")):
        l = pd.read_csv(CSV / lab / "labels.csv").label.to_numpy()
        named = fa3 = fa = 0
        for k in range(5):
            x = pd.read_csv(CSV / f"E29_meadf{fam}_sweep" / f"owa__phys__{X}_c1__seed{k}.csv")
            al, col = x.alarm.to_numpy().astype(bool), x.alarm_col.to_numpy()
            hit = np.flatnonzero(al & (l == 1))
            named += int(len(hit) > 0 and col[hit[0]] % J == 2)
            h = col[al & (l == 0)]
            fa += len(h)
            fa3 += int((h % J == 2).sum())
        put(S, f"ME-AD f{fam}: first fault alarm names joint 3", f"{named}/5", f"E29_meadf{fam}_sweep (c = 1)")
        put(S, f"ME-AD f{fam}: healthy false alarms naming joint 3 (base rate)", f"{fa3}/{fa} = {fa3 / max(fa, 1):.1%}",
            f"E29_meadf{fam}_sweep (c = 1)")


def rate():
    S = "5 wear-rate ranking (first alarm after onset, global ramps)"
    rows = []
    for k in range(10):
        for c in cells("E29_E2LFR", k):
            cond, slope = c.split("_s")
            rows.append(dict(cond=cond, slope=float(slope), rate=first_post("E29_E2LFR", k, c)[1]))
    r = pd.DataFrame(rows).dropna()
    put(S, "Spearman rho (rate estimate vs true slope), all 80", f"{spearmanr(r.rate, r.slope)[0]:.3f}", "E29_E2LFR")
    for cond, g in r.groupby("cond"):
        put(S, f"Spearman rho, {cond}", f"{spearmanr(g.rate, g.slope)[0]:.3f}", "E29_E2LFR")


def spans():
    S = "6 span sensitivity (spans x0.6 = 3/15/60, x2 = 10/50/200)"
    for s, name in (("A", "x0.6"), ("C", "x2")):
        lfr = coll(f"FIN_E21_{s}_LFR")
        bump = coll(f"FIN_E21_{s}_bump")
        loc = pd.concat([coll(f"FIN_E21_{s}_local_j{j}") for j in range(1, 7)])
        z = coll(f"FIN_E21_{s}_LFRZ")
        put(S, f"{name}: ramps / excursion / local, det and median delay",
            f"{int(lfr.detected.sum())}/80 {med(lfr.delay):g}; {int(bump.detected.sum())}/40 {med(bump.delay):g}; "
            f"{int(loc.detected.sum())}/60 {med(loc.delay):g}", f"FIN_E21_{s}_*")
        put(S, f"{name}: slope-0 streams with any alarm", f"{int((z.alarms > 0).sum())}/{len(z)}", f"FIN_E21_{s}_LFRZ")
        for fam, lab in (("1", "E1f1_mid"), ("2", "E1f2_mid")):
            r = phys(f"FIN_E21_{s}_meadf{fam}", lab)
            put(S, f"{name}: ME-AD f{fam} det / delay / FA per 1000",
                f"{int(r.detected.sum())}/5, {r.delay.median():g}, {r.fa_per_1000.mean():.2f}", f"FIN_E21_{s}_meadf{fam}")


def fresh_and_scores():
    S = "7 fresh streams (E30) and detector scores (E29, E31)"
    c = pd.read_csv(MET / "E30_cells.csv")
    c = c[c.monitor == "RATCHET-2X full re-arm"]
    for _, r in c.iterrows():
        put(S, f"E30 {r.cond}, slope {r.slope:g}: RATCHET-2X / frozen (paired ratio)",
            f"{r.x:g} / {r.frozen:g} ({r.ratio:.2f})", "E30_cells.csv")
    sc = pd.read_csv(MET / "E29_matched_scores.csv")
    for (g, det), a in sc.groupby(["group", "detector"]):
        put(S, f"scores at point A, {g} {det}: RATCHET-2 / frozen delay", f"{med(a.delay):g} / {med(a.ref_delay):g}",
            "E29_matched_scores.csv")
    cu = pd.read_csv(MET / "E31_curve.csv")
    cu = cu[cu.monitor == "ratchet2_ra"]
    for (g, det), a in cu.groupby(["group", "detector"]):
        put(S, f"operating points no slower than frozen, {g} {det}", f"{int(a.win.sum())}/{len(a)}", "E31_curve.csv")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for f in (benchmarks, healthy, me_ad, localisation, rate, spans, fresh_and_scores):
        f()
    put("8 unchanged by the re-arm", "NIST UR5 (E24): false alarms", "0 in 5/5 seeds (no alarm, so no re-arm)",
        "notes/nist_ratchet2x_results.md")
    put("8 unchanged by the re-arm", "runtime", "50 us per cycle, 56 s calibration (B = 200)", "scripts/runtime_bench.py")
    df = pd.DataFrame(ROWS)
    df.to_csv(MET / "final_numbers.csv", index=False)
    lines = ["# Final numbers (RATCHET-2X with full re-arm)", "",
             "Generated by `scripts/final_numbers.py`; do not edit by hand. Every number in the paper about the final "
             "detector comes from this table.", ""]
    for s, g in df.groupby("section", sort=True):
        lines += [f"## {s}", "", "| item | value | source |", "|---|---|---|"]
        lines += [f"| {r.item} | {r.value} | {r.source} |" for r in g.itertuples()]
        lines.append("")
    (REPO / "notes" / "final_numbers.md").write_text("\n".join(lines), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
