from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
sys.path.insert(0, str(REPO / "scripts"))
from e4t_eval import evaluate as kuka_eval

E7_MODES = ["oneway", "oneway_slow", "frozen", "symmetric"]


def runs(folder: str, recover_at: int | None = None) -> pd.DataFrame:
    rows = []
    for d in sorted((CSV / folder).iterdir()):
        if not d.is_dir():
            continue
        cond, slope = d.name.split("_s")
        lab = pd.read_csv(d / "labels.csv")
        onset = int(lab.loc[lab.label == 1, "order"].min()) if (lab.label == 1).any() else None
        for f in sorted(d.glob("owa__phys__*__seed*.csv")):
            x = pd.read_csv(f)
            if len(x) != len(lab) or not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
                raise ValueError(f"{f}: rows do not match labels.csv")
            al = x.alarm.to_numpy()
            r = dict(folder=folder, cond=cond, slope=float(slope), mode=x.strategy.iloc[0],
                     seed=int(x.seed.iloc[0]), alarms=int(al.sum()))
            if onset is not None:
                post = np.flatnonzero(al[onset:])
                r.update(pre_alarms=int(al[:onset].sum()), detected=int(len(post) > 0),
                         delay=float(post[0]) if len(post) else np.nan)
            if recover_at is not None:
                r.update(alarms_before_return=int(al[:recover_at].sum()),
                         alarms_after_return=int(al[recover_at:].sum()))
            rows.append(r)
    return pd.DataFrame(rows)


def cell(r: pd.DataFrame) -> pd.DataFrame:
    return r.groupby(["cond", "slope", "mode"]).agg(
        runs=("seed", "size"), detected=("detected", "sum"), median_delay=("delay", "median"),
        runs_with_pre_alarm=("pre_alarms", lambda v: int((v > 0).sum())))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    verdict = lambda ok: "HOLDS" if ok else "DOES NOT HOLD"

    e = pd.read_csv(MET / "E6S_e1f1_per_run.csv")
    e["missed"] = 1 - e.detected
    g = e.groupby(["detector", "system"]).agg(fa=("fa_per_1000", "mean"), missed=("missed", "sum")).unstack("system")
    s1 = (g.fa.oneway_slow < g.fa.oneway)
    print("ME-AD scores: FA/1000 (mean of 5 seeds) and missed seeds")
    print(g[[("fa", m) for m in ("oneway", "oneway_slow", "frozen")] +
            [("missed", m) for m in ("oneway", "oneway_slow", "frozen")]].round(3).to_string())
    print(f"S1: RATCHET-S FA < RATCHET FA for {int(s1.sum())}/{len(s1)} (need >= 8), "
          f"missed seeds total {int(g.missed.oneway_slow.sum())} (need 0) -> "
          f"{verdict(s1.sum() >= 8 and g.missed.oneway_slow.sum() == 0)}")
    s2 = g.fa.oneway_slow <= 2 * g.fa.frozen
    print(f"S2: RATCHET-S FA <= 2x frozen-reference FA for {int(s2.sum())}/{len(s2)} (need >= 7) -> "
          f"{verdict(s2.sum() >= 7)}")

    k = pd.read_csv(MET / "E6S_kuka_per_run.csv")
    k["det"] = (k.leak_alarms > 0).astype(int)
    kg = k.groupby(["detector", "system"]).agg(fa=("fa_per_1000", "mean"), det=("det", "sum"),
                                               delay_h=("delay_h", "mean")).unstack("system")
    print("\nKUKA scores")
    print(kg.round(2).to_string())
    phys = kuka_eval("E4_kuka_owa")
    phys["det"] = (phys.leak_alarms > 0).astype(int)
    pg = phys.groupby("mode").agg(fa=("fa_per_1000", "mean"), det=("det", "sum"), delay_h=("delay_h", "mean"))
    print("\nKUKA physics (E4, filtered)")
    print(pg.round(2).to_string())
    s3 = all(kg.det.oneway_slow[d] == 5 and kg.fa.oneway_slow[d] <= kg.fa.oneway[d] for d in kg.index) and \
        pg.det["oneway_slow"] == 5 and pg.fa["oneway_slow"] <= pg.fa["oneway"]
    print(f"S3: KUKA RATCHET-S 5/5 with FA <= RATCHET for AE, iforest and physics -> {verdict(s3)}")

    r2 = cell(runs("E2LF_ramp"))
    two = r2.unstack("mode")
    print("\nE2LF ramps")
    print(two[[(c, m) for c in ("detected", "median_delay", "runs_with_pre_alarm")
               for m in ("oneway", "oneway_slow", "frozen")]].to_string())
    sl = r2.xs("oneway_slow", level="mode")
    on = r2.xs("oneway", level="mode")
    z = runs("E2LFZ_owa")
    zs = z[z["mode"] == "oneway_slow"]
    clean0 = int((zs.alarms == 0).sum())
    ok4 = (sl.detected.sum() == 80 and (sl.runs_with_pre_alarm.sum() <= 4) and clean0 >= 18
           and bool((sl.median_delay <= 1.25 * on.median_delay).all()))
    print(f"S4: detected {int(sl.detected.sum())}/80, runs with pre-onset alarm {int(sl.runs_with_pre_alarm.sum())}"
          f", slope-0 clean {clean0}/{len(zs)}, delay ratio max {float((sl.median_delay / on.median_delay).max()):.2f}"
          f" -> {verdict(ok4)}")

    e7 = pd.concat([runs("E7_dip1").assign(dip=1), runs("E7_dip2").assign(dip=2)])
    c7 = e7.groupby(["dip", "cond", "slope", "mode"]).agg(
        detected=("detected", "sum"), median_delay=("delay", "median"),
        runs_with_pre_alarm=("pre_alarms", lambda v: int((v > 0).sum()))).unstack("mode")
    print("\nE7 dip then wear (10 runs per cell)")
    print(c7.to_string())
    fro_d, fro_t = c7.detected.frozen, c7.median_delay.frozen.fillna(np.inf)
    d1 = all(((c7.detected[m] >= fro_d) & (c7.median_delay[m].fillna(np.inf) < fro_t)).all()
             for m in ("oneway", "oneway_slow"))
    print(f"D1: both RATCHET variants detect >= frozen with shorter median delay in all 8 cells -> {verdict(d1)}")
    d2 = bool((c7.detected.symmetric <= c7.detected.oneway).all())
    print(f"D2: symmetric detects <= RATCHET in all 8 cells -> {verdict(d2)}")

    rc = runs("E7_dip2_recover", recover_at=600)
    rg = rc.groupby(["cond", "mode"]).agg(
        runs=("seed", "size"), alarm_after_return=("alarms_after_return", lambda v: int((v > 0).sum())),
        alarm_before_return=("alarms_before_return", lambda v: int((v > 0).sum()))).unstack("mode")
    print("\nE7c dip then harmless return at cycle 600 (no wear): runs with any alarm")
    print(rg.to_string())
    aa = rg.alarm_after_return
    d3 = bool(((aa.oneway >= 8) & (aa.oneway_slow >= 8) & (aa.frozen <= 2) & (aa.symmetric <= 2)).all())
    print(f"D3 (expected cost): RATCHET alarms after the return in >= 8/10, frozen/symmetric <= 2/10 -> {verdict(d3)}")

    pd.concat([e7, rc]).to_csv(MET / "E7_per_run.csv", index=False)


if __name__ == "__main__":
    main()
