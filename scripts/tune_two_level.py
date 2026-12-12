from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from fmask.strategies.two_level import combine

H_C = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8]
H_C_EXT = [10, 12, 15, 20]
W = [1, 5, 10, 20]
MARGIN = 1.5
EXPS = {"E2": "E2_ramp", "E2L": "E2L_ramp"}


def load_runs():
    runs = []
    for tag, folder in EXPS.items():
        root = REPO / "results" / "csv" / folder
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            lab = pd.read_csv(d / "labels.csv")[["cycle_id", "label", "order"]]
            for f in sorted(d.glob("core__*__guard__seed*.csv")):
                det, seed = f.name.split("__")[1], f.name.split("seed")[-1][:-4]
                f1 = d / f"core__{det}__finetune_recal__seed{seed}.csv"
                if not f1.exists():
                    continue
                g = pd.read_csv(f)[["cycle_id", "score", "alarm"]].merge(lab, on="cycle_id")
                l1 = pd.read_csv(f1)[["cycle_id", "alarm"]].rename(columns={"alarm": "a1"})
                g = g.merge(l1, on="cycle_id").sort_values("order")
                onset = int(g.order[g.label == 1].min())
                runs.append(dict(exp=tag, set=d.name, det=det, seed=int(seed), onset=onset,
                                 order=g.order.to_numpy(), S=g.score.to_numpy(), a2=g.alarm.to_numpy(),
                                 a1=g.a1.to_numpy()))
    return runs


def evaluate(r, h_c, w):
    _, al = combine(r["a1"], r["S"], r["a2"], h_c, w)
    pre = r["order"] < r["onset"]
    hits = np.flatnonzero(al.astype(bool) & ~pre)
    horizon = int((~pre).sum())
    delay = float(r["order"][hits[0]] - r["onset"]) if len(hits) else np.nan
    return int(al[pre].sum()), delay, (delay if len(hits) else float(horizon))


def main():
    runs = load_runs()
    n = {t: sum(r["exp"] == t for r in runs) for t in EXPS}
    print("runs:", n)
    rows = []
    for h_c in H_C + (H_C_EXT if "--extended" in sys.argv else []):
        for w in W:
            fa_m = sum(evaluate(r, h_c / MARGIN, w)[0] for r in runs)
            ev = [(r, *evaluate(r, h_c, w)) for r in runs]
            fa = sum(e[1] for e in ev)
            l = [e for e in ev if e[0]["exp"] == "E2L"]
            rows.append(dict(h_c=h_c, w=w, fa_total=fa, fa_total_margin=fa_m,
                             e2l_obj=np.mean([e[3] for e in l]),
                             e2l_missed=int(sum(np.isnan(e[2]) for e in l)),
                             e2_obj=np.mean([e[3] for e in ev if e[0]["exp"] == "E2"])))
    gl = [r for r in runs if r["exp"] == "E2L"]
    gobj = []
    for r in gl:
        pre = r["order"] < r["onset"]
        hits = np.flatnonzero(r["a2"].astype(bool) & ~pre)
        gobj.append(float(r["order"][hits[0]] - r["onset"]) if len(hits) else float((~pre).sum()))
    sw = pd.DataFrame(rows)
    out = REPO / "results" / "tuning_two_level"
    out.mkdir(parents=True, exist_ok=True)
    sw.to_csv(out / "sweep.csv", index=False)
    print(sw.to_string(index=False))
    print(f"guard alone: E2L objective {np.mean(gobj):.1f}")
    feas = sw[sw.fa_total_margin == 0]
    if feas.empty:
        print("no feasible setting")
        return
    best = feas.sort_values(["e2l_obj", "h_c", "w"], ascending=[True, False, True]).iloc[0]
    print(f"SELECTED h_c={best.h_c:g} w={int(best.w)} e2l_obj={best.e2l_obj:.1f}")


if __name__ == "__main__":
    main()
