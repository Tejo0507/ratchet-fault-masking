from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.metrics import mean_ci95

M = REPO / "results" / "metrics"
COMP = ["frozen", "finetune_recal", "conformal_adaptive", "guard", "guard_v2"]


def fmt(x, dp):
    m, h = mean_ci95(x)
    if m != m:
        return "–"
    return f"{m:.{dp}f}" if h != h else f"{m:.{dp}f} ± {h:.{dp}f}"


def e1(stream):
    old = pd.read_csv(M / ("E1f1_mid_per_run.csv" if stream == "f1" else "E1_mid_per_run.csv"))
    new = pd.read_csv(M / "E1_guardv2" / f"{stream}_mid_per_run.csv")
    pr = pd.concat([old[old.strategy.isin(COMP)], new], ignore_index=True)
    return pr


def e1_table(pr):
    cols = [("detection_delay", "delay", 0), ("missed", "missed", 0), ("false_alarms_per_1000_ref", "FA/1000 ref", 1),
            ("auroc", "AUROC", 2), ("auprc", "AUPRC", 2), ("alarm_rate_slow", "alarm slow", 3)]
    lines = ["| det | strategy | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for det in ["ae", "vae", "iforest"]:
        for st in COMP:
            g = pr[(pr.detector == det) & (pr.strategy == st)]
            if g.empty:
                continue
            cells = [f"{int(g[c].sum())}/{len(g)}" if c == "missed" else fmt(g[c], dp) for c, _, dp in cols]
            lines.append(f"| {det} | {st} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def e2():
    old = pd.read_csv(M / "E2_ramp_per_run.csv")
    new = pd.read_csv(M / "E2_guardv2_per_run.csv")
    return pd.concat([old[old.strategy.isin(COMP)], new], ignore_index=True)


def e2_table(pr, cond, det):
    g0 = pr[(pr.condition == cond) & (pr.detector == det)]
    slopes = sorted(g0.slope.unique(), reverse=True)
    lines = ["| strategy | " + " | ".join(f"s={s:g}" for s in slopes) + " | FA/1000 (all) | AUROC (mean over slopes) |",
             "|---" * (len(slopes) + 3) + "|"]
    for st in COMP:
        g = g0[g0.strategy == st]
        if g.empty:
            continue
        cells = [f"{fmt(g[g.slope == s].detection_delay, 0)} / {int(g[g.slope == s].missed.sum())}" for s in slopes]
        lines.append(f"| {st} | " + " | ".join(cells) + f" | {g.false_alarms_per_1000_ref.mean():.0f} | "
                     f"{fmt(g.groupby('seed').auroc.mean(), 3)} |")
    return "\n".join(lines)


def figure(e2pr, f1pr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cm = plt.get_cmap("tab10")
    g0 = e2pr[(e2pr.condition == "tasks") & (e2pr.detector == "ae")]
    for i, st in enumerate(COMP):
        g = g0[g0.strategy == st].groupby("slope").detection_delay
        x = 1 / np.array(sorted(g.groups))
        ax[0].plot(x, g.mean().sort_index().to_numpy(), marker="o", color=cm(i), label=st,
                   lw=2.4 if st.startswith("guard") else 1.2)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("ramp speed: cycles to reach 1 training std")
    ax[0].set_ylabel("delay (cycles, detected runs)")
    ax[0].set_title("(a) voraus-AD E2, AE, simulated tasks")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    g1 = f1pr[f1pr.detector == "ae"]
    for i, st in enumerate(COMP):
        g = g1[g1.strategy == st]
        if g.empty:
            continue
        fa, fah = mean_ci95(g.false_alarms_per_1000_ref)
        dl, dlh = mean_ci95(g.detection_delay)
        ax[1].errorbar(fa, dl, xerr=fah if fah == fah else 0, yerr=dlh if dlh == dlh else 0, fmt="o",
                       color=cm(i), capsize=3, ms=8, label=f"{st} (AUROC {g.auroc.mean():.2f})")
    ax[1].set_xscale("symlog", linthresh=1)
    ax[1].set_xlabel("false alarms per 1000 healthy reference cycles")
    ax[1].set_ylabel("detection delay (stream cycles)")
    ax[1].set_title("(b) ME-AD family 1, AE (mean ± 95% CI, 5 seeds)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    stage = sys.argv[1]
    if stage == "metrics":
        for s in ("f1_mid", "all16_mid"):
            d = REPO / "results" / "csv" / "E1_guardv2" / s
            if any(d.glob("core__*.csv")):
                (M / "E1_guardv2").mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, str(REPO / "scripts" / "compute_metrics.py"), "--experiment",
                                f"E1_guardv2/{s}", "--ref", "label0", "--slow-time", "0.80", "1.01"],
                               check=True, stdout=subprocess.DEVNULL)
                print("metrics", s)
        return
    f1 = e1("f1")
    print("### E1 f1 (family 1, AE)\n")
    print(e1_table(f1))
    if (M / "E1_guardv2" / "all16_mid_per_run.csv").exists():
        print("\n### E1 all16\n")
        print(e1_table(e1("all16")))
    pr2 = e2()
    for cond in ("tasks", "notask"):
        for det in ("ae", "iforest"):
            print(f"\n### E2 {cond} / {det}: delay / missed per slope\n")
            print(e2_table(pr2, cond, det))
    figure(pr2, f1, REPO / "notes" / "guard_v2_results.png")
    print("\nfigure -> notes/guard_v2_results.png")


if __name__ == "__main__":
    main()
