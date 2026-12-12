from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
MET = RES / "metrics"
FIG = REPO / "paper" / "figures"
TAB = REPO / "paper" / "tables"
CACHE = Path(os.environ.get("FMASK_MEAD_CACHE", "D:/Robot_Anomaly_Detection/cache/me_ad"))

MM = 1 / 25.4
W1, W2 = 85 * MM, 180 * MM
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "hatch.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})

COL = {
    "frozen": "#000000", "conformal": "#999999", "conformal_adaptive": "#CC79A7",
    "adabn": "#0072B2", "adabn_recal": "#56B4E9",
    "finetune": "#D55E00", "finetune_recal": "#E69F00",
    "taad": "#F0E442",
    "guard": "#009E73", "guard_v2": "#332288",
    "guard_nocusum": "#117733", "guard_nomk": "#999933", "guard_noreset": "#882255",
    "guard_noupdate": "#DDCC77", "guard_gap": "#44AA99",
}
MRK = {"frozen": "o", "conformal": "s", "conformal_adaptive": "D", "adabn": "^", "adabn_recal": "v",
       "finetune": "P", "finetune_recal": "X", "taad": "<", "guard": "*", "guard_v2": "h",
       "guard_nocusum": "s", "guard_nomk": "^", "guard_noreset": "v", "guard_noupdate": "D",
       "guard_gap": "o"}
HATCH = {"guard": "", "guard_nocusum": "//", "guard_nomk": "\\\\", "guard_noreset": "xx",
         "guard_noupdate": "..", "guard_gap": "--"}
MAIN = ["frozen", "conformal", "conformal_adaptive", "adabn", "adabn_recal", "finetune",
        "finetune_recal", "taad", "guard", "guard_v2"]
ABL = ["guard", "guard_nocusum", "guard_nomk", "guard_noreset", "guard_noupdate", "guard_gap"]
ABL_LABEL = {"guard": "guard", "guard_nocusum": "no CUSUM", "guard_nomk": "no MK",
             "guard_noreset": "no reset", "guard_noupdate": "no update", "guard_gap": "gap"}
LABEL = {s: s.replace("_", " ") for s in COL}
SLOPES = [0.02, 0.01, 0.005, 0.002, 0.001]


def ci95(x) -> tuple[float, float, int]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    m = float(x.mean())
    if n < 2:
        return m, np.nan, n
    return m, float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)), n


def fmt(m, c, n=None, dec=1, full=5) -> str:
    if not np.isfinite(m):
        return "–"
    s = f"{m:.{dec}f}" if not np.isfinite(c) else f"{m:.{dec}f} ± {c:.{dec}f}"
    if n is not None and n < full:
        s += f" (n={n})"
    return s


def tex_escape(s: str) -> str:
    s = re.sub(r"(?<![\w.])-(?=\d)", "−", s)
    return (s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("±", r"$\pm$").replace("–", "--").replace("−", "$-$"))


def write_tex(path: Path, header_rows: list[str], colspec: str, body: list[list[str] | str]) -> None:
    lines = [r"% requires \usepackage{booktabs}", r"\begin{tabular}{" + colspec + "}", r"\toprule"]
    lines += header_rows
    lines.append(r"\midrule")
    for r in body:
        if isinstance(r, str):
            lines.append(r)
        else:
            lines.append(" & ".join(tex_escape(c) if not c.startswith("\\") else c for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def savefig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def panel(ax, letter: str) -> None:
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


def rd(name: str) -> pd.DataFrame:
    return pd.read_csv(MET / name)


def load_e1f1() -> pd.DataFrame:
    a = rd("E1f1_mid_per_run.csv")
    b = pd.read_csv(MET / "E1_guardv2" / "f1_mid_per_run.csv")
    return pd.concat([a, b], ignore_index=True)


def load_e3() -> tuple[pd.DataFrame, pd.DataFrame]:
    out = []
    for s in ("nist", "nist_notemp"):
        a = rd(f"E3_{s}_per_run.csv")
        f = MET / f"E3_guardv2_{s}_per_run.csv"
        out.append(pd.concat([a, pd.read_csv(f)], ignore_index=True) if f.exists() else a)
    return out[0], out[1]


def load_e2() -> pd.DataFrame:
    return pd.concat([rd("E2_ramp_per_run.csv"), rd("E2_guardv2_per_run.csv")], ignore_index=True)


def agg_delay(g: pd.DataFrame) -> dict:
    m, c, n = ci95(g["detection_delay"])
    return {"delay_mean": m, "delay_ci": c, "delay_n": n, "missed": int(round(g["missed"].sum())),
            "n_seeds": len(g)}


def fig1() -> dict:
    d = RES / "csv" / "E1f1_mid"
    lab = pd.read_csv(d / "labels.csv")
    tk = lab["time_key"].to_numpy()
    ref = (lab["label"] == 0).to_numpy()
    fail_start = float(lab.loc[lab["label"] == 1, "time_key"].min())
    SLOW_LO, SLOW_HI, REF_LO, REF_HI = 0.80, 0.966, 0.50, 0.80
    win = 300

    def zroll(strategy: str, seed: int) -> np.ndarray:
        p = d / f"core__ae__{strategy}__seed{seed}.csv"
        x = pd.read_csv(p)
        assert (x["cycle_id"].to_numpy() == lab["cycle_id"].to_numpy()).all()
        s = x["score"].to_numpy(float)
        z = (s - s[ref].mean()) / s[ref].std(ddof=1)
        return pd.Series(z).rolling(win, center=True, min_periods=win // 4).mean().to_numpy()

    strategies = ["frozen", "finetune", "finetune_recal", "guard"]
    curves = {}
    for s in strategies:
        arr = np.stack([zroll(s, k) for k in range(5)])
        curves[s] = arr

    sm = pd.read_parquet(CACHE / "summary.parquet")
    f1ops = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103"]
    sm = sm[sm["op"].isin(f1ops)].copy()
    sm["tk"] = sm["rec_end"] / sm["rec_end"].max()
    sm = sm[sm["ok"] & np.isfinite(sm["tau3_rms"])]

    fig, (a0, a1) = plt.subplots(2, 1, figsize=(W2, 98 * MM), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 2.2], "hspace": 0.22})
    for op in f1ops:
        o = sm[sm["op"] == op].sort_values("tk")
        base = o.loc[o["j"] < 70, "tau3_rms"].mean()
        y = (o["tau3_rms"] - base).rolling(50, center=True, min_periods=10).median()
        a0.plot(o["tk"], y, color="0.35", lw=0.6, alpha=0.8)
    a0.set_ylabel("Torque RMS\nchange (Nm)")
    panel(a0, "(a)")

    for ax in (a0, a1):
        ax.axvspan(REF_LO, REF_HI, color="#DDDDDD", alpha=0.55, lw=0)
        ax.axvspan(SLOW_LO, SLOW_HI, color="#CFE3F3", alpha=0.7, lw=0)
        ax.axvspan(fail_start, 1.0, color="#F6C9A8", alpha=0.8, lw=0)
    a1.axhline(0, color="0.5", lw=0.5)
    order = ["frozen", "finetune", "finetune_recal", "guard"]
    for s in order:
        arr = curves[s]
        lo, hi = np.nanmin(arr, 0), np.nanmax(arr, 0)
        a1.fill_between(tk, lo, hi, color=COL[s], alpha=0.22, lw=0)
    for s in order:
        ls = "--" if s == "finetune_recal" else "-"
        a1.plot(tk, curves[s][0], color=COL[s], ls=ls, lw=1.1 if s != "finetune_recal" else 0.9)
    a1.set_xlim(0, 1.0)
    a1.set_xlabel("Time key (record counter / campaign maximum)")
    a1.set_ylabel("Standardised score, rolling mean (z)")
    panel(a1, "(b)")

    handles = [Line2D([], [], color=COL[s], ls="--" if s == "finetune_recal" else "-", lw=1.2,
                      label=LABEL[s]) for s in order]
    handles += [Patch(fc="#DDDDDD", label="reference window (0.50–0.80)"),
                Patch(fc="#CFE3F3", label="slow wear (0.80–0.966)"),
                Patch(fc="#F6C9A8", label=f"final failure files (from {fail_start:.3f})")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, columnspacing=1.2,
               handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.84, bottom=0.10)
    savefig(fig, "fig1_mead_f1_trajectories")
    lab1 = (lab["label"] == 1).to_numpy()
    ends = {}
    for s in order:
        x = pd.read_csv(d / f"core__ae__{s}__seed0.csv")["score"].to_numpy(float)
        ends[s] = float(((x - x[ref].mean()) / x[ref].std(ddof=1))[lab1].mean())
    slow = {s: float(np.nanmean(curves[s][0][(tk >= SLOW_LO) & (tk < SLOW_HI)])) for s in order}
    return {"fail_start": fail_start, "end_z": ends, "slow_z": slow}


def fig2(e2: pd.DataFrame) -> None:
    strat = ["frozen", "conformal", "conformal_adaptive", "adabn", "adabn_recal", "finetune",
             "finetune_recal", "guard", "guard_v2"]
    ae = e2[e2["detector"] == "ae"]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 105 * MM), sharex=True,
                            gridspec_kw={"hspace": 0.22, "wspace": 0.22})
    conds = [("tasks", "With task changes"), ("notask", "Without task changes")]
    for j, (cond, cname) in enumerate(conds):
        for k, s in enumerate(strat):
            off = 1 + 0.035 * (k - (len(strat) - 1) / 2)
            xs, dm, dc, mm_, mc = [], [], [], [], []
            for sl in SLOPES:
                g = ae[(ae["condition"] == cond) & (ae["strategy"] == s) & (np.isclose(ae["slope"], sl))]
                if g.empty:
                    continue
                a = agg_delay(g)
                m, c, _ = ci95(g["missed"])
                xs.append(sl * off); dm.append(a["delay_mean"]); dc.append(a["delay_ci"])
                mm_.append(m); mc.append(c)
            xs = np.array(xs)
            kw = dict(color=COL[s], marker=MRK[s], ms=3.4 if s != "guard" else 5, lw=0.8,
                      elinewidth=0.6, capsize=1.2, mew=0.4)
            axs[0, j].errorbar(xs, dm, yerr=np.nan_to_num(dc), **kw)
            axs[1, j].errorbar(xs, mm_, yerr=np.nan_to_num(mc), **kw)
        axs[0, j].text(0.5, 1.02, cname, transform=axs[0, j].transAxes, ha="center", va="bottom")
        axs[1, j].set_xscale("log")
        axs[1, j].set_xticks(SLOPES)
        axs[1, j].set_xticklabels([f"{x:g}" for x in SLOPES])
        axs[1, j].minorticks_off()
        axs[1, j].set_xlabel("Ramp speed (training std per cycle)")
        axs[1, j].set_ylim(-0.08, 1.08)
        axs[0, j].set_ylim(bottom=-5)
        panel(axs[0, j], "(a)" if j == 0 else "(b)")
        panel(axs[1, j], "(c)" if j == 0 else "(d)")
    axs[0, 0].set_ylabel("Detection delay (cycles)")
    axs[1, 0].set_ylabel("Missed rate (fraction of seeds)")
    handles = [Line2D([], [], color=COL[s], marker=MRK[s], ms=4 if s != "guard" else 6, lw=0.8,
                      label=LABEL[s]) for s in strat]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, columnspacing=1.0,
               handlelength=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.12)
    savefig(fig, "fig2_e2_delay_missed_vs_speed")


def bars(ax, names, means, cis, colors, hatches=None, annotate=True, width=0.75, x0=0.0,
         fmt_dec=0, ann_size=8, alpha=1.0):
    xs = np.arange(len(names)) + x0
    for i, (x, m, c, col) in enumerate(zip(xs, means, cis, colors)):
        h = hatches[i] if hatches else ""
        edge = "white" if h else ("black" if col in ("#F0E442", "#DDDDDD", "#DDCC77") else col)
        ax.bar(x, m if np.isfinite(m) else 0, width, color=col, hatch=h, edgecolor=edge, lw=0.4,
               alpha=alpha)
        if np.isfinite(c) and c > 0:
            ax.errorbar(x, m, yerr=c, color="black", lw=0.6, capsize=1.5, capthick=0.6)
        if annotate and np.isfinite(m):
            top = m + (c if np.isfinite(c) else 0)
            ax.text(x, top, f"{m:.{fmt_dec}f}", ha="center", va="bottom", fontsize=ann_size)
    return xs


def fa_stat(df: pd.DataFrame, col: str, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        m, c, n = ci95(g[col])
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "mean": m, "ci": c, "n": n})
    return pd.DataFrame(rows)


def fig3(e2: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={"wspace": 0.15,
                                                                    "width_ratios": [9, 7]})
    t = e2[e2["condition"] == "tasks"]
    for ax, det, name, letter in [(axs[0], "ae", "Autoencoder", "(a)"),
                                  (axs[1], "iforest", "Isolation Forest", "(b)")]:
        g = t[t["detector"] == det]
        names = [s for s in MAIN if s in set(g["strategy"])]
        per_seed = g.groupby(["strategy", "seed"])["false_alarms_per_1000_ref"].mean().reset_index()
        st = fa_stat(per_seed, "false_alarms_per_1000_ref", ["strategy"]).set_index("strategy")
        bars(ax, names, [st.loc[s, "mean"] for s in names], [st.loc[s, "ci"] for s in names],
             [COL[s] for s in names])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([LABEL[s] for s in names], rotation=40, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 790)
        ax.text(0.5, 1.02, name, transform=ax.transAxes, ha="center", va="bottom")
        panel(ax, letter)
    axs[0].set_ylabel("False alarms per 1000 healthy cycles")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.90, bottom=0.30)
    savefig(fig, "fig3_e2_false_alarms_tasks")


def fig4(e3: pd.DataFrame, e3n: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(W2, 68 * MM), gridspec_kw={"wspace": 0.15,
                                                                    "width_ratios": [8, 6]})
    for ax, det, name, letter in [(axs[0], "ae", "Autoencoder", "(a)"),
                                  (axs[1], "iforest", "Isolation Forest", "(b)")]:
        a = e3[e3["detector"] == det]
        names = [s for s in MAIN if s in set(a["strategy"])]
        sa = fa_stat(a, "fa_per_1000", ["strategy"]).set_index("strategy")
        sb = fa_stat(e3n[e3n["detector"] == det], "fa_per_1000", ["strategy"]).set_index("strategy")
        w = 0.38
        bars(ax, names, [sa.loc[s, "mean"] for s in names], [sa.loc[s, "ci"] for s in names],
             [COL[s] for s in names], width=w, x0=-w / 2 - 0.01, ann_size=8)
        bars(ax, names, [sb.loc[s, "mean"] for s in names], [sb.loc[s, "ci"] for s in names],
             [COL[s] for s in names], hatches=["////"] * len(names), width=w, x0=w / 2 + 0.01,
             ann_size=8, alpha=0.75)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([LABEL[s] for s in names], rotation=40, ha="right", rotation_mode="anchor")
        ax.text(0.5, 1.02, name, transform=ax.transAxes, ha="center", va="bottom")
        ax.margins(y=0.12)
        panel(ax, letter)
    axs[0].set_ylabel("False alarms per 1000 cycles")
    fig.legend(handles=[Patch(fc="0.55", ec="0.55", label="all 60 channels"),
                        Patch(fc="white", ec="0.3", hatch="////", label="no temperature (54 channels)")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.82, bottom=0.27)
    savefig(fig, "fig4_e3_false_alarms")


def fig5(e1: pd.DataFrame, e2: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(W2, 105 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.70, wspace=0.34, left=0.075, right=0.995, top=0.88,
                          bottom=0.15)
    a_d1, a_d2, a_d3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    a_f1, a_f2 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1:])
    f1 = e1[(e1["detector"] == "ae") & e1["strategy"].isin(ABL)]
    ae = e2[(e2["detector"] == "ae") & e2["strategy"].isin(ABL)]

    rows = {s: agg_delay(f1[f1["strategy"] == s]) for s in ABL}
    bars(a_d1, ABL, [rows[s]["delay_mean"] for s in ABL], [rows[s]["delay_ci"] for s in ABL],
         [COL[s] for s in ABL], hatches=[HATCH[s] for s in ABL], annotate=False)
    for i, s in enumerate(ABL):
        if rows[s]["missed"] > 0:
            top = np.nan_to_num(rows[s]["delay_mean"]) + np.nan_to_num(rows[s]["delay_ci"])
            a_d1.text(i, top, f"{rows[s]['missed']}/5\nmissed", ha="center", va="bottom", fontsize=8)
    a_d1.set_ylabel("Detection delay (cycles)")
    a_d1.margins(y=0.2)
    a_d1.set_ylim(bottom=0)
    for ax, cond, letter in [(a_d2, "tasks", "(b)"), (a_d3, "notask", "(c)")]:
        for k, s in enumerate(ABL):
            off = 1 + 0.04 * (k - (len(ABL) - 1) / 2)
            xs, dm, dc = [], [], []
            for sl in SLOPES:
                g = ae[(ae["condition"] == cond) & (ae["strategy"] == s) & np.isclose(ae["slope"], sl)]
                a = agg_delay(g)
                if a["delay_n"] == 0:
                    continue
                xs.append(sl * off); dm.append(a["delay_mean"]); dc.append(np.nan_to_num(a["delay_ci"]))
            if xs:
                ax.errorbar(xs, dm, yerr=dc, color=COL[s], marker=MRK[s], ms=3.2 if s != "guard" else 5,
                            lw=0.8, elinewidth=0.6, capsize=1.2, mew=0.4)
        ax.set_xscale("log")
        ax.set_xticks(SLOPES)
        ax.set_xticklabels([f"{x:g}" for x in SLOPES], rotation=40)
        ax.minorticks_off()
        ax.set_xlabel("Ramp speed (std per cycle)")
        ax.set_ylim(bottom=-5)
        ax.text(0.5, 1.02, "E2, task changes" if cond == "tasks" else "E2, no task changes",
                transform=ax.transAxes, ha="center", va="bottom")
        panel(ax, letter)
    a_d1.text(0.5, 1.02, "E1 family 1", transform=a_d1.transAxes, ha="center", va="bottom")
    panel(a_d1, "(a)")
    fr = {s: ci95(f1.loc[f1["strategy"] == s, "false_alarms_per_1000_ref"]) for s in ABL}
    bars(a_f1, ABL, [fr[s][0] for s in ABL], [fr[s][1] for s in ABL], [COL[s] for s in ABL],
         hatches=[HATCH[s] for s in ABL], fmt_dec=1, ann_size=8)
    a_f1.set_ylabel("False alarms per 1000\nreference cycles")
    a_f1.margins(y=0.2)
    a_f1.set_ylim(bottom=0)
    panel(a_f1, "(d)")
    w = 0.38
    for off, cond, alpha in [(-w / 2 - 0.01, "tasks", 1.0), (w / 2 + 0.01, "notask", 0.6)]:
        ps = ae[ae["condition"] == cond].groupby(["strategy", "seed"])["false_alarms_per_1000_ref"] \
            .mean().reset_index()
        st = fa_stat(ps, "false_alarms_per_1000_ref", ["strategy"]).set_index("strategy")
        bars(a_f2, ABL, [st.loc[s, "mean"] for s in ABL], [st.loc[s, "ci"] for s in ABL],
             [COL[s] for s in ABL], hatches=[HATCH[s] for s in ABL], width=w, x0=off, fmt_dec=0,
             ann_size=8, alpha=alpha)
    a_f2.text(0.5, 1.02, "E2 (left bar: task changes, right bar: no task changes)",
              transform=a_f2.transAxes, ha="center", va="bottom")
    a_f2.set_ylabel("False alarms per 1000\nhealthy cycles")
    a_f2.margins(y=0.2)
    a_f2.set_ylim(bottom=0)
    panel(a_f2, "(e)")
    for ax in (a_d1, a_f1, a_f2):
        ax.set_xticks(range(len(ABL)))
        ax.set_xticklabels([ABL_LABEL[s] for s in ABL], rotation=40, ha="right", rotation_mode="anchor")
    handles = [Line2D([], [], color=COL[s], marker=MRK[s], ms=4 if s != "guard" else 6, lw=0.8,
                      label=ABL_LABEL[s]) for s in ABL]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=1.6)
    savefig(fig, "fig5_guard_ablations")


def table_e1(e1: pd.DataFrame) -> pd.DataFrame:
    d = e1[(e1["detector"] == "ae") & e1["strategy"].isin(MAIN)]
    na_mask = {"guard", "guard_v2"}
    rows = []
    for s in MAIN:
        g = d[d["strategy"] == s]
        if g.empty:
            continue
        r = {"strategy": s, **agg_delay(g)}
        for k, col in [("fa", "false_alarms_per_1000_ref"), ("auroc", "auroc"), ("auprc", "auprc"),
                       ("mask_final", "masking_score"), ("mask_slow", "masking_score_slow"),
                       ("alarm_slow", "alarm_rate_slow")]:
            m, c, n = ci95(g[col])
            if s in na_mask and k.startswith("mask"):
                m, c, n = np.nan, np.nan, 0
            r[f"{k}_mean"], r[f"{k}_ci"], r[f"{k}_n"] = m, c, n
        rows.append(r)
    t = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    out = t.copy()
    out.insert(1, "display_delay", [fmt(r.delay_mean, r.delay_ci, r.delay_n, 0) for r in t.itertuples()])
    out.to_csv(TAB / "e1_family1.csv", index=False)
    body = []
    for r in t.itertuples():
        body.append([r.strategy, fmt(r.delay_mean, r.delay_ci, r.delay_n, 0), f"{r.missed}/{r.n_seeds}",
                     fmt(r.fa_mean, r.fa_ci, None, 1), fmt(r.auroc_mean, r.auroc_ci, None, 2),
                     fmt(r.auprc_mean, r.auprc_ci, None, 2),
                     fmt(r.mask_final_mean, r.mask_final_ci, None, 2).replace("–", "n/a"),
                     fmt(r.mask_slow_mean, r.mask_slow_ci, None, 2).replace("–", "n/a"),
                     fmt(r.alarm_slow_mean, r.alarm_slow_ci, None, 3)])
    hdr = ["Strategy & Delay (cycles) & Missed & FA/1000 & AUROC & AUPRC & Mask (final) & Mask (slow) "
           r"& Alarm rate (slow) \\"]
    write_tex(TAB / "e1_family1.tex", hdr, "lrrrrrrrr", body)
    return t


def table_e1_detectors(e1: pd.DataFrame) -> pd.DataFrame:
    dets = [("ae", "Autoencoder"), ("vae", "VAE"), ("iforest", "Isolation Forest")]
    rows = []
    for det, _ in dets:
        for s in MAIN + [a for a in ABL if a != "guard"]:
            g = e1[(e1["detector"] == det) & (e1["strategy"] == s)]
            if g.empty:
                continue
            r = {"detector": det, "strategy": s, **agg_delay(g)}
            for k, col in [("fa", "false_alarms_per_1000_ref"), ("auroc", "auroc"), ("auprc", "auprc"),
                           ("alarm_slow", "alarm_rate_slow")]:
                r[f"{k}_mean"], r[f"{k}_ci"], r[f"{k}_n"] = ci95(g[col])
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "e1_family1_detectors.csv", index=False)
    body = []
    for det, dn in dets:
        sub = t[t["detector"] == det]
        if sub.empty:
            continue
        if body:
            body.append(r"\midrule")
        body.append(r"\multicolumn{6}{l}{\emph{" + dn + r"}}\\")
        for r in sub.itertuples():
            body.append([r.strategy, fmt(r.delay_mean, r.delay_ci, r.delay_n, 0), f"{r.missed}/{r.n_seeds}",
                         fmt(r.fa_mean, r.fa_ci, None, 1), fmt(r.auroc_mean, r.auroc_ci, None, 2),
                         fmt(r.alarm_slow_mean, r.alarm_slow_ci, None, 3)])
    hdr = [r"Strategy & Delay (cycles) & Missed & FA/1000 & AUROC & Alarm rate (slow) \\"]
    write_tex(TAB / "e1_family1_detectors.tex", hdr, "lrrrrr", body)
    return t


def e2_long(e2: pd.DataFrame, strategies: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for (det, cond, s, sl), g in e2.groupby(["detector", "condition", "strategy", "slope"]):
        if strategies and s not in strategies:
            continue
        r = {"detector": det, "condition": cond, "strategy": s, "slope": sl, **agg_delay(g)}
        for k, col in [("fa", "false_alarms_per_1000_ref"), ("auroc", "auroc"), ("masking", "masking_score")]:
            m, c, n = ci95(g[col])
            r[f"{k}_mean"], r[f"{k}_ci"] = m, c
        rows.append(r)
    return pd.DataFrame(rows)


def delay_cell(r) -> str:
    if r is None:
        return "–"
    if r.delay_n == 0:
        return f"– ({r.missed}/{r.n_seeds})"
    s = fmt(r.delay_mean, r.delay_ci, None, 0)
    if r.delay_n < r.n_seeds and not np.isfinite(r.delay_ci):
        s += f" (n={r.delay_n})"
    return s + (f" ({r.missed}/{r.n_seeds})" if r.missed else "")


def table_e2(e2: pd.DataFrame) -> pd.DataFrame:
    strategies = [s for s in MAIN if s != "taad"]
    t = e2_long(e2, strategies)
    t["slope"] = t["slope"].astype(float)
    t.to_csv(TAB / "e2_summary.csv", index=False)
    body = []
    for cond, cname in [("tasks", "With task changes"), ("notask", "Without task changes")]:
        body.append(r"\midrule" if body else "")
        body.append(r"\multicolumn{7}{l}{\emph{" + cname + r"} (autoencoder)}\\")
        for s in strategies:
            sub = t[(t["detector"] == "ae") & (t["condition"] == cond) & (t["strategy"] == s)]
            if sub.empty:
                continue
            fa = sub.iloc[0]
            cells = [s, fmt(fa.fa_mean, fa.fa_ci, None, 0)]
            for sl in SLOPES:
                q = sub[np.isclose(sub["slope"], sl)]
                cells.append(delay_cell(q.iloc[0] if len(q) else None))
            body.append(cells)
    body = [b for b in body if b != ""]
    hdr = [r"Strategy & FA/1000 & \multicolumn{5}{c}{Delay in cycles (missed seeds of 5 in brackets) at ramp speed} \\",
           r"\cmidrule(lr){3-7}",
           "& & 0.02 & 0.01 & 0.005 & 0.002 & 0.001 \\\\"]
    write_tex(TAB / "e2_summary.tex", hdr, "lrrrrrr", body)
    return t


def table_e3(e3: pd.DataFrame, e3n: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for det in ["ae", "iforest"]:
        for s in MAIN:
            r = {"detector": det, "strategy": s}
            have = False
            for tag, df in [("all", e3), ("notemp", e3n)]:
                g = df[(df["detector"] == det) & (df["strategy"] == s)]
                if g.empty:
                    continue
                have = True
                for k, col in [("fa", "fa_per_1000"), ("fa_train", "fa_per_1000_train_cond"),
                               ("fa_changed", "fa_per_1000_shifted")]:
                    m, c, n = ci95(g[col])
                    r[f"{tag}_{k}_mean"], r[f"{tag}_{k}_ci"] = m, c
            if have:
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "e3_summary.csv", index=False)
    body = []
    for det, dn in [("ae", "Autoencoder"), ("iforest", "Isolation Forest")]:
        if body:
            body.append(r"\midrule")
        body.append(r"\multicolumn{5}{l}{\emph{" + dn + r"}}\\")
        for r in t[t["detector"] == det].itertuples():
            body.append([r.strategy, fmt(r.all_fa_mean, r.all_fa_ci, None, 0),
                         fmt(r.all_fa_changed_mean, r.all_fa_changed_ci, None, 0),
                         fmt(r.notemp_fa_mean, r.notemp_fa_ci, None, 0),
                         fmt(r.notemp_fa_changed_mean, r.notemp_fa_changed_ci, None, 0)])
    hdr = [r"& \multicolumn{2}{c}{All 60 channels} & \multicolumn{2}{c}{No temperature (54 ch.)} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Strategy & FA/1000 (all) & FA/1000 (changed cond.) & FA/1000 (all) & FA/1000 (changed cond.) \\"]
    write_tex(TAB / "e3_summary.tex", hdr, "lrrrr", body)
    return t


def table_ablation(e1: pd.DataFrame, e2: pd.DataFrame) -> pd.DataFrame:
    f1 = e1[(e1["detector"] == "ae") & e1["strategy"].isin(ABL)]
    long_rows = []
    for s in ABL:
        g = f1[f1["strategy"] == s]
        r = {"experiment": "E1 family 1", "condition": "", "slope": np.nan, "strategy": s, **agg_delay(g)}
        for k, col in [("fa", "false_alarms_per_1000_ref"), ("auroc", "auroc")]:
            m, c, _ = ci95(g[col])
            r[f"{k}_mean"], r[f"{k}_ci"] = m, c
        long_rows.append(r)
    e2l = e2_long(e2[e2["detector"] == "ae"], ABL)
    for r in e2l.to_dict("records"):
        long_rows.append({"experiment": "E2", **{k: r[k] for k in ["condition", "slope", "strategy",
                          "delay_mean", "delay_ci", "delay_n", "missed", "n_seeds", "fa_mean", "fa_ci",
                          "auroc_mean", "auroc_ci"]}})
    t = pd.DataFrame(long_rows)
    t.to_csv(TAB / "ablation.csv", index=False)
    show = [0.005, 0.001]
    body = []
    for s in ABL:
        a = t[(t["experiment"] == "E1 family 1") & (t["strategy"] == s)].iloc[0]
        cells = [ABL_LABEL[s], delay_cell(a), fmt(a.fa_mean, a.fa_ci, None, 1)]
        for cond in ["tasks", "notask"]:
            sub = t[(t["experiment"] == "E2") & (t["condition"] == cond) & (t["strategy"] == s)]
            cells.append(fmt(sub.iloc[0].fa_mean, sub.iloc[0].fa_ci, None, 0))
            for sl in show:
                q = sub[np.isclose(sub["slope"], sl)]
                cells.append(delay_cell(q.iloc[0] if len(q) else None))
        body.append(cells)
    hdr = [r"& \multicolumn{2}{c}{E1 family 1} & \multicolumn{3}{c}{E2, task changes} & \multicolumn{3}{c}{E2, no task changes} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
           r"Variant & Delay & FA/1000 & FA/1000 & Delay (0.005) & Delay (0.001) & FA/1000 & Delay (0.005) & Delay (0.001) \\"]
    write_tex(TAB / "ablation.tex", hdr, "lrrrrrrrr", body)
    return t


def check(e1, e2, e3, e3n) -> list[str]:
    msgs = []

    def cmp(tag, mine, ref, tol=1e-6):
        if (pd.isna(mine) and pd.isna(ref)):
            return
        if pd.isna(mine) != pd.isna(ref) or abs(mine - ref) > tol * max(1, abs(ref)):
            msgs.append(f"{tag}: mine={mine} summary={ref}")

    s = rd("E1f1_mid_summary.csv")
    for r in s.itertuples():
        g = e1[(e1["detector"] == r.detector) & (e1["strategy"] == r.strategy)]
        cmp(f"E1f1 {r.strategy} delay", agg_delay(g)["delay_mean"], r.detection_delay_mean)
        cmp(f"E1f1 {r.strategy} delay ci", agg_delay(g)["delay_ci"], r.detection_delay_ci95)
        cmp(f"E1f1 {r.strategy} FA", ci95(g["false_alarms_per_1000_ref"])[0], r.false_alarms_per_1000_ref_mean)
        cmp(f"E1f1 {r.strategy} auroc ci", ci95(g["auroc"])[1], r.auroc_ci95)
    for sl in SLOPES:
        for cond in ["tasks", "notask"]:
            for pre, per in [("E2_ramp", rd("E2_ramp_per_run.csv")), ("E2_guardv2", rd("E2_guardv2_per_run.csv"))]:
                f = MET / pre / f"{cond}_s{sl}_summary.csv"
                if not f.exists():
                    msgs.append(f"missing {f.name}")
                    continue
                for r in pd.read_csv(f).itertuples():
                    g = per[(per["detector"] == r.detector) & (per["strategy"] == r.strategy)
                            & (per["condition"] == cond) & np.isclose(per["slope"], sl)]
                    a = agg_delay(g)
                    cmp(f"E2 {cond} {sl} {r.detector} {r.strategy} delay", a["delay_mean"], r.detection_delay_mean)
                    cmp(f"E2 {cond} {sl} {r.detector} {r.strategy} FA", ci95(g["false_alarms_per_1000_ref"])[0],
                        r.false_alarms_per_1000_ref_mean)
    for tag, per, sfs in [("E3", e3, ["E3_nist_summary.csv", "E3_guardv2_nist_summary.csv"]),
                          ("E3n", e3n, ["E3_nist_notemp_summary.csv", "E3_guardv2_nist_notemp_summary.csv"])]:
        for r in pd.concat([rd(sf) for sf in sfs if (MET / sf).exists()]).itertuples():
            g = per[(per["detector"] == r.detector) & (per["strategy"] == r.strategy)]
            cmp(f"{tag} {r.detector} {r.strategy} FA", ci95(g["fa_per_1000"])[0], r.fa_per_1000)
            cmp(f"{tag} {r.detector} {r.strategy} FA ci", ci95(g["fa_per_1000"])[1], r.fa_per_1000_ci, 1e-5)
    return msgs


def write_captions(f1info: dict, e1t: pd.DataFrame, e2: pd.DataFrame, e3: pd.DataFrame, e3n: pd.DataFrame,
                   ablt: pd.DataFrame) -> None:
    g = lambda s, col: float(e1t.loc[e1t["strategy"] == s, col].iloc[0])
    ae_t = e2[(e2["detector"] == "ae") & (e2["condition"] == "tasks")]
    fa = lambda s: ci95(ae_t[ae_t["strategy"] == s].groupby("seed")["false_alarms_per_1000_ref"].mean())
    fz_fa, ft_fa, gd_fa = fa("frozen"), fa("finetune"), fa("guard")
    ca_fa = fa("conformal_adaptive")
    e3a = lambda df, s: ci95(df[(df["detector"] == "ae") & (df["strategy"] == s)]["fa_per_1000"])
    fz_all, fz_nt = e3a(e3, "frozen"), e3a(e3n, "frozen")
    gd_all, gd_nt = e3a(e3, "guard"), e3a(e3n, "guard")
    g2_all, g2_nt = e3a(e3, "guard_v2"), e3a(e3n, "guard_v2")
    lines = [
        "# Figure captions",
        "",
        "Generated by `scripts/make_figures.py`; the numbers in the captions are computed from `results/`. "
        "All error bars and shaded bands are described in the captions. Intervals are 95% t-intervals over 5 seeds.",
        "",
        "**Figure 1.** Anomaly scores on ME-AD family 1 (autoencoder, 8 operations interleaved). "
        "(a) The joint-3 torque RMS of each operation, shown as the change from its healthy level "
        "(rolling median of 50 cycles); it stays flat until the last few files and then rises sharply. "
        "(b) Rolling mean (300 cycles) of the score after standardising each run on the reference window "
        "(time key 0.50-0.80). Lines are seed 0 and bands show the minimum to maximum over the 5 seeds. "
        "The finetune_recal line (dashed) lies on top of finetune because re-calibration only moves the "
        "threshold, not the scores. The guard score is a CUSUM statistic, standardised in the same way; its band is wide in the slow-wear "
        "phase because the guard's alarm and reset times differ between seeds. "
        f"Grey is the reference window, blue the slow-wear phase (0.80-0.966) and orange the final failure "
        f"files (from time key {f1info['fail_start']:.3f}). "
        f"In the failure files the frozen score reaches about z = {f1info['end_z']['frozen']:.1f}, but "
        f"finetune only reaches about z = {f1info['end_z']['finetune']:.1f}, so the fault is partly hidden.",
        "",
        "**Figure 2.** Detection delay and missed rate against ramp speed in E2 (voraus-AD, autoencoder). "
        "Left column: the stream has task changes. Right column: no task changes. Top row: mean detection "
        "delay over the seeds that found the ramp, with 95% CI error bars. Bottom row: fraction of the 5 seeds "
        "that missed the ramp, with 95% CI error bars. Ramp speed is in training standard deviations per cycle "
        "(log axis); points of different strategies are shifted a little sideways so they can be seen. "
        "With task changes, the delay of the baselines mostly measures alarms caused by the tasks, not by the "
        "ramp. Without task changes, finetune and adabn miss the slowest ramps and the guard does not.",
        "",
        "**Figure 3.** False alarms per 1000 healthy cycles in E2 when the stream has task changes, "
        "for the autoencoder (a) and the Isolation Forest (b). Bars are means over 5 seeds and error bars are "
        f"95% CIs. The frozen autoencoder gives {fz_fa[0]:.0f} false alarms per 1000 cycles and finetune "
        f"{ft_fa[0]:.0f}, while the guard gives {gd_fa[0]:.0f} and conformal_adaptive {ca_fa[0]:.0f}.",
        "",
        "**Figure 4.** False alarms per 1000 cycles in E3 (NIST UR5, no fault in the data), for the autoencoder "
        "(a) and the Isolation Forest (b). Solid bars use all 60 channels and hatched bars drop the six joint "
        "temperature channels. Bars are means over 5 seeds with 95% CI error bars. For the frozen autoencoder the "
        f"rate falls from {fz_all[0]:.0f} to {fz_nt[0]:.0f} without the temperature channels, "
        f"so most of its false alarms come from temperature. The guard gives {gd_all[0]:.0f} and "
        f"{gd_nt[0]:.0f}"
        + (f", and guard_v2 gives {g2_all[0]:.0f} and {g2_nt[0]:.0f}." if g2_all[2] else "."),
        "",
        "**Figure 5.** Ablations of the guard (autoencoder). (a, d) E1 family 1: detection delay and false "
        "alarms per 1000 reference cycles. (b, c) E2 detection delay against ramp speed with and without task "
        "changes. (e) E2 false alarms per 1000 healthy cycles (left bar: with task changes, right bar: "
        "without). Error bars are 95% CIs over 5 seeds. Delay uses only the seeds that detected the fault; "
        "variants that missed every seed have no point (for example the gap variant without task changes).",
        "",
    ]
    (FIG / "CAPTIONS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare aggregates with *_summary.csv files")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    e1, e2 = load_e1f1(), load_e2()
    e3, e3n = load_e3()

    info = fig1()
    fig2(e2)
    fig3(e2)
    fig4(e3, e3n)
    fig5(e1, e2)
    e1t = table_e1(e1)
    table_e2(e2)
    table_e3(e3, e3n)
    ablt = table_ablation(e1, e2)
    table_e1_detectors(e1)
    write_captions(info, e1t, e2, e3, e3n, ablt)
    if a.check:
        m = check(e1, e2, e3, e3n)
        print(f"check: {len(m)} mismatch(es)")
        for x in m[:30]:
            print("  ", x)
    print("done:", FIG, TAB)
    return 0


if __name__ == "__main__":
    sys.exit(main())
