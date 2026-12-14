from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CSV = REPO / "results" / "csv"
sys.path.insert(0, str(REPO / "scripts"))
from run_score_owa import SEEDS, SOURCES


def delays(folder: str) -> pd.DataFrame:
    lab = pd.read_csv(CSV / "E1f1_mid" / "labels.csv")
    l0, l1 = (lab.label == 0).to_numpy(), (lab.label == 1).to_numpy()
    first1 = int(np.flatnonzero(l1)[0])
    rows = []
    for src in SOURCES["E1f1"]:
        for m in ("oneway", "frozen"):
            for s in SEEDS:
                x = pd.read_csv(CSV / folder / f"sowa__{src}__{m}__seed{s}.csv")
                if not (x.cycle_id.to_numpy() == lab.cycle_id.to_numpy()).all():
                    raise ValueError(f"{folder} {src}: rows do not match labels")
                al = x.alarm.to_numpy().astype(bool)
                hit = np.flatnonzero(al & l1)
                rows.append(dict(det=src, mode=m, seed=s, detected=int(len(hit) > 0),
                                 delay=float(hit[0] - first1) if len(hit) else np.inf,
                                 fa=1000 * al[l0].mean()))
    return pd.DataFrame(rows)


def ok(b):
    return "HOLDS" if b else "DOES NOT HOLD"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    res = {X: delays(f"E1f1_scoreowa{'' if X == 0 else f'_bump{X}'}") for X in (0, 3, 6)}
    med = pd.concat({X: r.groupby(["det", "mode"]).delay.median().unstack("mode") for X, r in res.items()}, axis=1)
    miss = pd.concat({X: r.groupby(["det", "mode"]).detected.apply(lambda v: int((v == 0).sum())).unstack("mode")
                      for X, r in res.items()}, axis=1)
    fa = pd.concat({X: r.groupby(["det", "mode"]).fa.mean().unstack("mode") for X, r in res.items()}, axis=1)
    print("Median delay to the real wear (cycles; inf = missed in the median), by excursion size X")
    print(med.to_string())
    print("\nMissed seeds (of 5)")
    print(miss.to_string())
    print("\nFA per 1000 label-0 cycles")
    print(fa.round(2).to_string())
    v1 = int(miss[3].oneway.sum() + miss[6].oneway.sum())
    print(f"\nV1: RATCHET missed seeds at X=3 and 6: {v1} -> {ok(v1 == 0)}")
    fr_up = int((med[6].frozen > med[0].frozen).sum())
    tol = np.maximum(0.10 * med[0].oneway, 5)
    on_same = int((np.abs(med[6].oneway - med[0].oneway) <= tol).sum())
    print(f"V2: frozen slower at X=6 than X=0 for {fr_up}/9 (>= 5); RATCHET within tolerance for {on_same}/9 (>= 7)"
          f" -> {ok(fr_up >= 5 and on_same >= 7)}")
    v3 = int((med[6].oneway < med[6].frozen).sum())
    print(f"V3: RATCHET faster than frozen at X=6 for {v3}/9 (>= 6) -> {ok(v3 >= 6)}")


if __name__ == "__main__":
    main()
