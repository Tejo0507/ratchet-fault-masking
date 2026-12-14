from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import MET, phys
from e14_eval import inf, ok


def point_a(r: pd.DataFrame, other: str) -> pd.DataFrame:
    rows = []
    for seed, x in r.groupby("seed"):
        ref = x[(x.base == "frozen") & (x.c == 1.0)].iloc[0]
        o = x[x.base == other].sort_values("c")
        okc = o[o.fa_per_1000 <= ref.fa_per_1000 + 1e-12]
        pick = okc.iloc[0] if len(okc) else o.iloc[-1]
        rows.append(dict(seed=seed, frozen_fa=ref.fa_per_1000, frozen_det=ref.detected, frozen_delay=ref.delay,
                         c=pick.c, fa=pick.fa_per_1000, det=pick.detected, delay=pick.delay, matched=len(okc) > 0))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    out, verdict = [], {}
    for fam, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid")):
        r = phys(f"E17_meadf{fam[1]}_sweep", lab)
        r["c"] = r["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
        r["base"] = r["mode"].str.replace(r"_c[\d.]+$", "", regex=True)
        for other, name in (("ratchet2_aug", "RATCHET-2X"), ("ratchet2", "RATCHET-2")):
            A = point_a(r, other)
            A.insert(0, "monitor", name)
            A.insert(0, "family", fam)
            out.append(A)
            md, mf = float(np.median(inf(A.delay))), float(np.median(inf(A.frozen_delay)))
            print(f"\nME-AD {fam}, {name} at frozen's FA (point A), per seed:")
            print(A.round(2).to_string(index=False))
            print(f"  median delay {md} vs frozen {mf}; detected {int(A.det.sum())}/5; matched {int(A.matched.sum())}/5")
            if other == "ratchet2_aug":
                verdict[fam] = A.det.sum() == 5 and md <= mf
    pd.concat(out).to_csv(MET / "E17_matched.csv", index=False)
    print(f"\nS1 (f1): {ok(verdict['f1'])}")
    print(f"S2 (f2): {ok(verdict['f2'])}")


if __name__ == "__main__":
    main()
