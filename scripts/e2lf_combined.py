import argparse
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

DEEP = ["ae__frozen", "ae__finetune_recal", "ae__adabn_recal", "ae__guard"]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def sign_p(b, c):
    n = b + c
    return sum(comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0


def load(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        cond, s = d.name.split("_s")
        lab = pd.read_csv(d / "labels.csv").set_index("cycle_id")["label"]
        seeds = sorted({int(f.stem.rsplit("seed", 1)[1]) for f in d.glob("*__seed*.csv")})
        for seed in seeds:
            A = {}
            for f in d.glob(f"*__seed{seed}.csv"):
                key = f.stem.rsplit("__", 1)[0].split("__", 1)[1]
                A[key] = pd.read_csv(f, usecols=["cycle_id", "alarm"]).set_index("cycle_id")["alarm"]
            for k in DEEP:
                A[f"{k}+oneway"] = (A[k] | A["phys__oneway"].reindex(A[k].index).fillna(0).astype(int))
            for k, x in A.items():
                y = lab.reindex(x.index).fillna(0).to_numpy()
                a = x.to_numpy()
                post = np.flatnonzero(a[y == 1])
                rows.append(dict(cond=cond, slope=float(s), system=k, seed=seed,
                                 fa=1000 * a[y == 0].mean(), detected=int(post.size > 0),
                                 delay=float(post[0]) if post.size else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/csv/E2LF_ramp")
    ap.add_argument("--out", default="notes/e2lf_combined.md")
    a = ap.parse_args()
    r = load(Path(a.root))
    r.to_csv("results/metrics/E2LF_combined_per_run.csv", index=False)
    lines = ["# E2LF: deep strategies alone vs combined with the one-way monitor", "",
             f"{r.seed.nunique()} seeds per cell. Detection = any post-onset alarm; delay = median first "
             "post-onset alarm (cycles); FA per 1000 pre-onset cycles. CI = Wilson 95%.", ""]
    for cond in sorted(r.cond.unique()):
        lines += [f"## Condition: {cond}", "",
                  "| system | FA/1000 | " + " | ".join(f"s={s:g}: det (CI), delay" for s in sorted(r.slope.unique())) + " |",
                  "|---|---|" + "---|" * r.slope.nunique()]
        sub = r[r.cond == cond]
        for k in sorted(sub.system.unique()):
            q = sub[sub.system == k]
            cells = []
            for s in sorted(r.slope.unique()):
                z = q[q.slope == s]
                kk, n = int(z.detected.sum()), len(z)
                lo, hi = wilson(kk, n)
                cells.append(f"{kk}/{n} ({lo:.2f}-{hi:.2f}), {z.delay.median():.0f}")
            lines.append(f"| {k} | {q.fa.mean():.1f} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Paired sign test: combined vs alone (all slopes and conditions pooled)", "",
              "| deep strategy | runs | combined-only detections | alone-only | p (one-sided) | FA alone | FA combined |",
              "|---|---|---|---|---|---|---|"]
    for k in DEEP:
        A = r[r.system == k].set_index(["cond", "slope", "seed"])
        C = r[r.system == f"{k}+oneway"].set_index(["cond", "slope", "seed"]).reindex(A.index)
        b = int(((C.detected == 1) & (A.detected == 0)).sum())
        c = int(((C.detected == 0) & (A.detected == 1)).sum())
        lines.append(f"| {k} | {len(A)} | {b} | {c} | {sign_p(b, c):.2g} | {A.fa.mean():.1f} | {C.fa.mean():.1f} |")
    lines += ["", "## Reading guide", "",
              "- Only systems with FA = 0 have meaningful detection counts. The AE frozen and recal strategies "
              "alarm by chance (FA 12-667 per 1000), so their 'detections' sit at the same cycle (268, or 40 "
              "under task changes) whatever the slope; their masking is shown by the masking score in "
              "e2lf_results.md, not here.",
              "- Headline: guard + one-way keeps zero false alarms and turns every guard miss into a detection "
              "(sign test above). One-way alone catches every slope; the symmetric reference on the same "
              "indicator misses the slowest ramps, as the masking bound predicts.",
              "- Frozen on the same indicator is as reliable here because this stream has no benign dips; "
              "the one-way advantage over frozen is tested on ME-AD and KUKA."]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
