from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from e13_eval import MET, phys
from e14_eval import inf, ok
from e17_eval import point_a


def sweep(exp, lab):
    r = phys(exp, lab)
    r["c"] = r["mode"].str.extract(r"_c([\d.]+)$")[0].astype(float)
    r["base"] = r["mode"].str.replace(r"_c[\d.]+$", "", regex=True)
    return r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200)
    x29 = pd.read_csv(MET / "E29_matched_phys.csv")
    out, verdict = [], {}
    for fam, lab in (("f1", "E1f1_mid"), ("f2", "E1f2_mid")):
        fz = sweep(f"E17_meadf{fam[1]}_sweep", lab)
        rp = sweep(f"E35_meadf{fam[1]}_sweep", lab)
        nominal = rp[rp.c == 1.0]
        A = point_a(pd.concat([fz[fz.base == "frozen"], rp]), "oneway_peer").assign(family=fam)
        out.append(A)
        md, mf = float(np.median(inf(A.delay))), float(np.median(inf(A.frozen_delay)))
        mx = float(np.median(inf(x29[x29.family == fam].delay)))
        verdict[fam] = A.det.sum() == 5 and md <= mf
        print(f"\nME-AD {fam}: RATCHET-P at nominal threshold: FA {nominal.fa_per_1000.mean():.2f} per 1000, "
              f"detected {int(nominal.detected.sum())}/5, median delay {nominal.delay.median():g}")
        print(f"RATCHET-P at the frozen reference's false-alarm rate (point A), per seed:")
        print(A.round(2).to_string(index=False))
        print(f"Q{fam[1]}: median delay {md:g} vs frozen {mf:g}; detected {int(A.det.sum())}/5; matched "
              f"{int(A.matched.sum())}/5 -> {ok(verdict[fam])}")
        print(f"Q3 ({fam}): RATCHET-P {md:g} vs RATCHET-2X (full re-arm, E29 point A) {mx:g}")
    pd.concat(out).to_csv(MET / "E35_matched.csv", index=False)


if __name__ == "__main__":
    main()
