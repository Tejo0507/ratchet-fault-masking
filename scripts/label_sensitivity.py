from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from fmask import metrics as M
import compute_metrics

CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
SRC = CSV / "E1f1_mid"
CUTS = [0.75, 0.80, 0.85]
MID_LO = 0.50
COLS = ["detection_delay", "missed", "false_alarms_per_1000", "false_alarms_per_1000_ref", "alarm_rate_slow",
        "auroc", "auprc", "rise_adaptive", "rise_frozen", "masking_score", "rise_slow_adaptive",
        "rise_slow_frozen", "masking_score_slow"]
STRATS = ["frozen", "conformal", "conformal_adaptive", "adabn", "adabn_recal", "taad", "finetune",
          "finetune_recal", "guard", "guard_nocusum", "guard_nomk", "guard_noreset", "guard_noupdate", "guard_gap"]
DETS = ["ae", "vae", "iforest"]


def tag(x):
    return f"E1f1_mid_ref{int(round(x * 100)):03d}"


def relabel(lab: pd.DataFrame, x: float) -> pd.DataFrame:
    out = lab.copy()
    tk = out.time_key.to_numpy(float)
    one = (lab.label == 1).to_numpy()
    out["label"] = np.where(one, 1, np.where((tk >= MID_LO) & (tk < x), 0, -1))
    return out


def link_scores(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(SRC.glob("core__*.csv")):
        t = dst / f.name
        if t.exists():
            if os.path.samefile(f, t) or f.stat().st_size == t.stat().st_size:
                continue
            t.unlink()
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)


def main():
    lab = pd.read_csv(SRC / "labels.csv")
    assert (relabel(lab, 0.80).label.to_numpy() == lab.label.to_numpy()).all(), "relabel(0.80) != dataset_mid"
    frames = []
    for x in CUTS:
        d = CSV / tag(x)
        link_scores(d)
        relabel(lab, x).to_csv(d / "labels.csv", index=False)
        n0 = int((relabel(lab, x).label == 0).sum())
        with contextlib.redirect_stdout(io.StringIO()):
            rc = compute_metrics.main(["--experiment", tag(x), "--ref", "label0", "--slow-time", f"{x:.2f}", "1.01"])
        assert rc == 0
        pr = pd.read_csv(MET / f"{tag(x)}_per_run.csv")
        pr.insert(0, "cut", x)
        frames.append(pr)
        print(f"cut {x:.2f}: {n0} label-0 cycles, {int((lab.label == 1).sum())} label-1 cycles, "
              f"{int(((lab.time_key >= x) & (lab.label != 1)).sum())} slow-phase cycles, {len(pr)} runs")
    allpr = pd.concat(frames, ignore_index=True)

    old = pd.read_csv(MET / "E1f1_mid_per_run.csv")
    a = allpr[allpr.cut == 0.80].drop(columns="cut")
    m = a.merge(old, on=["method", "detector", "strategy", "seed"], suffixes=("_n", "_o"))
    worst, ok = 0.0, len(m) == len(old) == len(a)
    for c in COLS:
        x, y = m[c + "_n"].to_numpy(float), m[c + "_o"].to_numpy(float)
        ok &= np.array_equal(np.isnan(x), np.isnan(y))
        f = ~np.isnan(x)
        if f.any():
            worst = max(worst, float(np.abs(x[f] - y[f]).max()))
    ok &= worst <= 1e-9
    print(f"check: cut 0.80 reproduces results/metrics/E1f1_mid_per_run.csv: {'IDENTICAL' if ok else 'DIFFERENT'} "
          f"({len(m)} runs, max abs diff {worst:.1e})")

    rows = []
    for (det, st, x), g in allpr.groupby(["detector", "strategy", "cut"]):
        r = dict(detector=det, strategy=st, cut=x, n_seeds=len(g),
                 missed_count=int(np.nansum(g.missed)), detection_n=int(g.detection_delay.notna().sum()))
        for c in COLS:
            r[c + "_mean"], r[c + "_ci95"] = M.mean_ci95(g[c])
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(MET / "label_sensitivity_E1f1.csv", index=False)

    def f(m, c, d):
        if not np.isfinite(m):
            return "–"
        return f"{m:.{d}f}" if not np.isfinite(c) else f"{m:.{d}f} ± {c:.{d}f}"

    for det in DETS:
        print(f"\n### {det}")
        print("| strategy | cut | delay | missed | FA/1000 ref | AUROC | mask final | mask slow | "
              "rise slow frozen / adapt | alarm slow |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for st in STRATS:
            for x in CUTS:
                r = s[(s.detector == det) & (s.strategy == st) & (s.cut == x)]
                if r.empty:
                    continue
                r = r.iloc[0]
                g = st.startswith("guard")
                print(f"| {st} | {x:.2f} | {f(r.detection_delay_mean, r.detection_delay_ci95, 0)} | "
                      f"{r.missed_count}/{r.n_seeds} | "
                      f"{f(r.false_alarms_per_1000_ref_mean, r.false_alarms_per_1000_ref_ci95, 1)} | "
                      f"{f(r.auroc_mean, r.auroc_ci95, 2)} | "
                      f"{'n/a' if g else f(r.masking_score_mean, r.masking_score_ci95, 2)} | "
                      f"{'n/a' if g else f(r.masking_score_slow_mean, r.masking_score_slow_ci95, 2)} | "
                      f"{'n/a' if g else f'{r.rise_slow_frozen_mean:.2f} / {r.rise_slow_adaptive_mean:.2f}'} | "
                      f"{f(r.alarm_rate_slow_mean, r.alarm_rate_slow_ci95, 3)} |")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_st = ["frozen", "adabn", "taad", "finetune"]
    colors = {0.75: "#4C72B0", 0.80: "#55A868", 0.85: "#C44E52"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, det in zip(axes, DETS):
        sts = [t for t in plot_st if ((s.detector == det) & (s.strategy == t)).any()]
        xs = np.arange(len(sts))
        for k, x in enumerate(CUTS):
            r = [s[(s.detector == det) & (s.strategy == t) & (s.cut == x)].iloc[0] for t in sts]
            ax.bar(xs + (k - 1) * 0.26, [q.rise_slow_adaptive_mean for q in r], 0.26,
                   yerr=[q.rise_slow_adaptive_ci95 for q in r], capsize=2, color=colors[x],
                   label=f"cut {x:.2f}")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(sts)
        ax.set_title(det.upper() if det != "iforest" else "Isolation Forest")
    axes[0].set_ylabel("slow-phase rise (z, ref-window units)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("ME-AD family 1: slow-phase score rise for three reference/slow cuts "
                 "(mean ± 95% CI, 5 seeds)", fontsize=9)
    fig.tight_layout()
    fig.savefig(REPO / "notes" / "label_sensitivity.png", dpi=300)
    print("\nfigure -> notes/label_sensitivity.png (strategies with the same scores as frozen or as their "
          "parent are not drawn: conformal*, *_recal; guard scores are CUSUM values)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
