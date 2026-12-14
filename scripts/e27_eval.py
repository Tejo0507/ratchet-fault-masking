from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import MET, phys
from e14_eval import inf, ok
from e17_eval import point_a


def sweep(folder, lab):
    r = phys(folder, lab)
    r["c"] = r["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
    r["base"] = r["mode"].str.replace(r"_c[\d.]+$", "", regex=True)
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out, v = [], {}
    e17 = {"f1": 65.0, "f2": 194.0}
    for fam, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid")):
        fz = sweep(f"E17_meadf{fam[1]}_sweep", lab)
        xf = sweep(f"E27_meadf{fam[1]}_sweep", lab)
        xf["base"] = "ratchet2_aug_floor"
        r = pd.concat([fz[fz.base == "frozen"], xf])
        A = point_a(r, "ratchet2_aug_floor")
        A.insert(0, "family", fam)
        out.append(A)
        md, mf = float(np.median(inf(A.delay))), float(np.median(inf(A.frozen_delay)))
        print(f"\nME-AD {fam}, RATCHET-2XF at frozen's FA (point A):")
        print(A.round(2).to_string(index=False))
        print(f"  median delay {md} vs frozen {mf} (RATCHET-2X in E17: {e17[fam]}); "
              f"detected {int(A.det.sum())}/5; matched {int(A.matched.sum())}/5")
        v[fam] = A.det.sum() == 5 and md <= mf
    pd.concat(out).to_csv(MET / "E27_matched.csv", index=False)
    print(f"\nM1 (f1): {ok(v['f1'])}\nM2 (f2): {ok(v['f2'])}")


if __name__ == "__main__":
    main()
