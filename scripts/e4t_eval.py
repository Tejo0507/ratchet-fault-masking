import argparse
from pathlib import Path

import pandas as pd

CSV = Path(__file__).resolve().parents[1] / "results" / "csv"


def evaluate(exp: str) -> pd.DataFrame:
    lab = pd.read_csv(CSV / exp / "labels.csv")
    t_leak = lab.loc[lab.phase == "leak", "time_key"].min()
    rows = []
    for f in sorted((CSV / exp).glob("owa__phys__*__seed*.csv")):
        x = pd.read_csv(f).merge(lab[["cycle_id", "phase", "time_key"]], on="cycle_id", how="left")
        h, lk = x[x.phase == "healthy"], x[x.phase == "leak"]
        post = x[(x.time_key >= t_leak) & (x.alarm == 1)]
        delay_h = (post.time_key.min() - t_leak) if len(post) else float("nan")
        rows.append(dict(exp=exp, mode=x.strategy.iloc[0], seed=int(x.seed.iloc[0]),
                         n_healthy=len(h), fa_per_1000=1000 * h.alarm.mean(),
                         leak_alarms=int(lk.alarm.sum()), delay_h=delay_h))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["E4T_kuka_owa_plain", "E4T_kuka_owa_tempcov", "E4_kuka_owa"])
    a = ap.parse_args()
    r = pd.concat([evaluate(e) for e in a.exps])
    r.to_csv(CSV.parent / "metrics" / "E4T_per_run.csv", index=False)
    s = r.groupby(["exp", "mode"]).agg(n_healthy=("n_healthy", "first"), fa_mean=("fa_per_1000", "mean"),
                                       fa_max=("fa_per_1000", "max"), leak_alarms=("leak_alarms", "mean"),
                                       seeds_detect=("leak_alarms", lambda v: int((v > 0).sum())),
                                       delay_h=("delay_h", "mean")).round(2)
    print(s.to_string())
    one = r[r["mode"] == "oneway"].set_index(["exp", "seed"])
    p, t = one.loc["E4T_kuka_owa_plain"], one.loc["E4T_kuka_owa_tempcov"]
    print(f"\nQ1 plain oneway FA/1000 mean {p.fa_per_1000.mean():.2f} > 5: {p.fa_per_1000.mean() > 5}")
    q2 = (t.fa_per_1000 <= 5).sum() == len(t) and t.fa_per_1000.mean() < p.fa_per_1000.mean()
    print(f"Q2 tempcov oneway FA/1000 per seed {list(t.fa_per_1000.round(2))} (<=5 all and < plain): {q2}")
    q3 = (t.leak_alarms > 0).sum() == len(t) and t.delay_h.mean() <= 24
    print(f"Q3 tempcov oneway detects {int((t.leak_alarms > 0).sum())}/{len(t)}, mean delay {t.delay_h.mean():.1f} h "
          f"(<= 24 h): {q3}")


if __name__ == "__main__":
    main()
