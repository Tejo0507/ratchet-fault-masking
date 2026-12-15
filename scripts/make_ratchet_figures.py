from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
FIG = REPO / "paper" / "figures"
MET = REPO / "results" / "metrics"
CSV = REPO / "results" / "csv"
TRACE = REPO / "results" / "cache_owa" / "trace_me_ad_f1_seed0.npz"

MM = 1 / 25.4
W1, W2 = 85 * MM, 180 * MM
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "mathtext.default": "regular",
})
C_R, C_F, C_S, C_G = "#D55E00", "#000000", "#0072B2", "#7F7F7F"
C_MID = "#009E73"
PH_REF, PH_SLOW, PH_FAIL = "#E8E8E8", "#D6E6F2", "#F6CDB0"
CAPTIONS: dict[str, str] = {}


def savefig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"ratchet_{name}.png", dpi=300)
    fig.savefig(FIG / f"ratchet_{name}.pdf")
    plt.close(fig)
    print("wrote", f"ratchet_{name}")


def panel(ax, letter: str, x=-0.07, y=1.02) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def trace() -> dict:
    if TRACE.exists():
        z = np.load(TRACE)
        return {k: z[k] for k in z.files}
    import ratchet_trace as rt
    h_fit, t_fit, h_str, t_str, cid = rt.load("me_ad_f1")
    tr = rt.trace_r2(rt.fitted_monitor(h_fit, t_fit, h_str, t_str, 0), h_str, t_str)
    assert rt.check("me_ad_f1", 0, tr), "replay differs from the frozen run"
    out = {"t": t_str, "cid": cid, **tr}
    np.savez(TRACE, **out)
    return out


def labels_f1() -> pd.DataFrame:
    return pd.read_csv(CSV / "E29_meadf1_sweep" / "labels.csv")


def shade_phases(ax) -> None:
    ax.axvspan(0.50, 0.80, color=PH_REF, lw=0, zorder=0)
    ax.axvspan(0.80, 0.966, color=PH_SLOW, lw=0, zorder=0)
    ax.axvspan(0.975, 1.0, color=PH_FAIL, lw=0, zorder=0)


def fig_mechanism() -> None:
    tr, L = trace(), labels_f1().set_index("cycle_id")
    tk = L.loc[tr["cid"], "time_key"].to_numpy()
    task, col = 4, 8
    c = list(tr["cols"]).index(col)
    m = (tr["t"] == task) & np.isfinite(tr["score"])
    x = tk[m]
    z, mid, slow, r = tr["z"][m, c], tr["sm"][m, 1, c], tr["sm"][m, 2, c], tr["r"][m, c]
    sc, al, acol = tr["score"][m], tr["alarm"][m] == 1, tr["alarm_col"][m]

    fig, axs = plt.subplots(3, 1, figsize=(W2, 118 * MM), sharex=True,
                            gridspec_kw={"height_ratios": [1.25, 1, 0.9], "hspace": 0.18})
    a, b, d = axs
    for ax in axs:
        shade_phases(ax)
    a.plot(x, z, color="#BDBDBD", lw=0.35, zorder=1, label="indicator $z$ (per cycle)")
    a.plot(x, mid, color=C_MID, lw=0.7, zorder=2, label="level $m^{mid}$ (span 25)")
    a.axhline(0, color=C_F, lw=0.9, ls=(0, (4, 2)), zorder=3, label="frozen reference (calibration level)")
    a.plot(x, slow, color=C_S, lw=1.1, zorder=4, label="two-way reference $m^{slow}$ (span 100)")
    a.step(x, r, where="post", color=C_R, lw=1.3, zorder=5, label="RATCHET reference $r$ (running min.)")
    a.set_ylabel("Joint-3 peer contrast (z)")
    a.set_ylim(-4.2, 8.5)
    a.legend(ncol=3, loc="upper left", frameon=False, handlelength=2.2, columnspacing=1.2,
             bbox_to_anchor=(0.0, 1.32))
    panel(a, "a")

    b.axhline(0, color="0.5", lw=0.5)
    b.plot(x, mid - 0.0, color=C_F, lw=0.9, ls=(0, (4, 2)), label="frozen: $m^{mid}-0$")
    b.plot(x, mid - slow, color=C_S, lw=1.0, label="two-way: $m^{mid}-m^{slow}$")
    b.plot(x, mid - r, color=C_R, lw=1.1, label="RATCHET: $m^{mid}-r$")
    b.set_ylabel("Gap to reference (z)")
    b.set_ylim(-3, 8.5)
    b.legend(ncol=3, loc="upper left", frameon=False)
    panel(b, "b")

    d.plot(x, sc, color=C_R, lw=0.6)
    d.axhline(1.0, color="0.2", lw=0.7, ls=":")
    d.text(0.012, 1.05, "alarm threshold", fontsize=6.5, va="bottom", color="0.2")
    j3 = al & np.isin(acol, [2, 8])
    oth = al & ~np.isin(acol, [2, 8])
    d.plot(x[j3], np.full(j3.sum(), -0.25), "|", color=C_R, ms=6, mew=0.9, label="alarm naming joint 3")
    d.plot(x[oth], np.full(oth.sum(), -0.25), "|", color=C_G, ms=6, mew=0.9, label="alarm naming another joint")
    d.set_ylim(-0.55, 2.6)
    d.set_ylabel("max$_c$ $S_c/h_c$")
    d.set_xlabel("Time key (record counter / campaign maximum)")
    d.set_xlim(0, 1)
    d.legend(ncol=2, loc="upper left", frameon=False)
    panel(d, "c")
    for ax, lab, xx in ((a, "reference window", 0.65), (a, "slow wear", 0.883)):
        ax.text(xx, 8.2, lab, ha="center", va="top", fontsize=6.5, color="0.25")
    a.text(0.9875, 8.6, "failure", ha="center", va="bottom", fontsize=6.5, color="0.25")
    savefig(fig, "mechanism")

    sw = (x >= 0.80) & (x < 0.966)
    ref = (x >= 0.50) & (x < 0.80)
    n_al, n_j3 = int(al.sum()), int(j3.sum())
    frozen_ref = float(np.median(mid[ref]))
    CAPTIONS["mechanism"] = (
        "RATCHET-2X on real gearbox wear (ME-AD family 1, operation 1100, seed 0; the frozen E29 run, "
        "replayed to record its internal state, with all alarms and alarm columns identical to the stored run). "
        "(a) The joint-3 peer-contrast column: per-cycle indicator (grey), its mid smoother (green), the frozen "
        "reference (dashed), a two-way reference that follows the slow smoother (blue), and RATCHET's one-way "
        "reference r (vermilion). The indicator first drifts down (harmless); r follows it down and then holds, "
        "while the slow smoother rises with the wear. Upward steps of r are re-arms at alarms. "
        "(b) The gap between the current level and each reference: the two-way gap stays near zero during the "
        f"slow-wear phase (masking), the RATCHET gap grows. Over the slow-wear phase the median gap is "
        f"{np.median((mid - slow)[sw]):.2f} z (two-way) against {np.median((mid - r)[sw]):.2f} z (RATCHET). "
        "The frozen gap is negative for most of the stream because the indicator drifted down harmlessly after "
        f"calibration (median {frozen_ref:.2f} z in the reference window), so wear must first climb back to the "
        "calibration level before a frozen detector responds; the one-way reference starts from the lower level. "
        f"(c) The RATCHET-2X alarm statistic over all 12 columns of this operation; {n_al} alarms on this "
        f"operation, {n_j3} of them naming joint 3. Shading: reference window (grey), slow wear (blue), failure "
        "files (orange).")


def _box(ax, x, y, w, h, title, body=None, fc="#FFFFFF", ec="0.25", lw=0.8, tsize=7.2, bsize=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h - 0.018, title, ha="center", va="top", fontsize=tsize, fontweight="bold", zorder=3)
    if body:
        ax.text(x + w / 2, y + h - 0.062, body, ha="center", va="top", fontsize=bsize, zorder=3,
                linespacing=1.35)


def _arrow(ax, p, q, color="0.2", lw=0.9, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=8, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", ls=ls, zorder=4,
                                 shrinkA=0, shrinkB=0))


def _robot(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Polygon([(-0.55, 0), (0.55, 0), (0.38, 0.28), (-0.38, 0.28)], closed=True,
                         fc="#D9D9D9", ec="0.3", lw=0.7, zorder=2))
    pts = np.array([[0, 0.28], [0, 0.95], [0.55, 1.85], [1.45, 2.15], [1.95, 1.95], [2.2, 1.55], [2.4, 1.3]])
    ax.plot(pts[:, 0], pts[:, 1], color="0.4", lw=3.0, solid_capstyle="round", zorder=2)
    off = {1: (-0.42, 0.0), 2: (-0.42, 0.05), 3: (0.0, 0.3), 4: (0.0, 0.3), 5: (0.38, 0.12), 6: (0.38, 0.0)}
    for k, (px, py) in enumerate(pts[1:7], start=1):
        worn = k == 3
        ax.add_patch(Circle((px, py), 0.15, fc=C_R if worn else "white", ec="0.2", lw=0.8, zorder=3))
        ax.text(px + off[k][0], py + off[k][1], f"J{k}", fontsize=6, ha="center", va="center", zorder=4,
                color=C_R if worn else "0.1", fontweight="bold" if worn else "normal")
    ex = pts[-1]
    ax.plot([ex[0], ex[0] + 0.2, ex[0] + 0.2], [ex[1], ex[1] - 0.1, ex[1] - 0.35], color="0.4", lw=1.3, zorder=2)
    ax.plot([ex[0], ex[0] - 0.05, ex[0] - 0.05], [ex[1], ex[1] - 0.2, ex[1] - 0.42], color="0.4", lw=1.3, zorder=2)
    ax.set_xlim(-0.8, 2.9)
    ax.set_ylim(-0.1, 2.5)
    ax.text(1.05, -0.12, "worn gearbox: J3", ha="center", va="top", fontsize=6, color=C_R)


def _spark(fig, rect, x, ys, colors, lws, styles=None, ylim=None, steps=None):
    ax = fig.add_axes(rect)
    for i, (y, c, lw) in enumerate(zip(ys, colors, lws)):
        ls = (styles or ["-"] * len(ys))[i]
        if steps and steps[i]:
            ax.step(x, y, where="post", color=c, lw=lw, ls=ls)
        else:
            ax.plot(x, y, color=c, lw=lw, ls=ls)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
        sp.set_color("0.6")
        sp.set_visible(True)
    ax.set_xlim(x.min(), x.max())
    if ylim:
        ax.set_ylim(*ylim)
    return ax


def fig_method() -> None:
    tr, L = trace(), labels_f1().set_index("cycle_id")
    tk = L.loc[tr["cid"], "time_key"].to_numpy()
    m = (tr["t"] == 4) & np.isfinite(tr["score"])
    c8, c2 = list(tr["cols"]).index(8), list(tr["cols"]).index(2)
    x = tk[m]
    sl = slice(None, None, 3)

    fig = plt.figure(figsize=(W2, 92 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    FW = 92 / 180

    _robot(fig, [0.005, 0.60, 0.145, 0.33])
    ax.text(0.0775, 0.585, "six-axis arm: per-cycle\njoint torque and speed", ha="center", va="top", fontsize=6.2)
    _box(ax, 0.175, 0.60, 0.19, 0.37, "Joint indicators",
         "dissipation $h_{tj}$, cycle t, joint j\noriented so wear raises it")
    _box(ax, 0.39, 0.60, 0.19, 0.37, "Peer contrast",
         "$d_{tj} = z_{tj} - $median$_{k\\neq j}\\, z_{tk}$\n12 columns: 6 raw + 6 peer")
    _box(ax, 0.605, 0.60, 0.185, 0.37, "Per-task z-score",
         "mean, sd per task from healthy\ndata; one state per task")
    _box(ax, 0.815, 0.60, 0.175, 0.37, "Three EWMAs",
         "spans 5 / 25 / 100\n$m^{f}$,  $m^{mid}$,  $m^{s}$")
    _box(ax, 0.815, 0.10, 0.175, 0.39, "One-way reference",
         "$r_t$ = min($r_{t-1}$, $m^{s}_t$): follows\nharmless falls, never wear", fc="#FBE9DD", ec=C_R, lw=1.1)
    _box(ax, 0.605, 0.10, 0.185, 0.39, "Statistic",
         "$S_c$ = max$_k$ ($m^{k}_c - r_c$) / $\\sigma_k$\n$\\sigma_k$: EWMA white-noise sd")
    _box(ax, 0.39, 0.10, 0.19, 0.39, "Alarm",
         "alarm if max$_c$ $S_c/h_c$ > 1\n$h_c$: bootstrap, family-wise $\\beta$ = 0.05", fc="#F2F2F2")
    _box(ax, 0.175, 0.10, 0.19, 0.39, "Output",
         "peer column: one joint (Tier 1)\nraw column: whole robot (Tier 2)")
    for (p, q) in (((0.15, 0.785), (0.175, 0.785)), ((0.365, 0.785), (0.39, 0.785)),
                   ((0.58, 0.785), (0.605, 0.785)), ((0.79, 0.785), (0.815, 0.785)),
                   ((0.9025, 0.60), (0.9025, 0.49)), ((0.815, 0.295), (0.79, 0.295)),
                   ((0.605, 0.295), (0.58, 0.295)), ((0.39, 0.295), (0.365, 0.295))):
        _arrow(ax, p, q)
    ax.plot([0.485, 0.485, 0.9025], [0.10, 0.055, 0.055], color=C_R, lw=0.9, zorder=4)
    _arrow(ax, (0.9025, 0.055), (0.9025, 0.10), color=C_R)
    ax.text(0.694, 0.045, "full re-arm at each alarm:  $m^{f}$, $m^{s}$, $r$ ← $m^{mid}$", ha="center",
            va="top", fontsize=6.4, color=C_R)

    SY, SH = 0.625, 0.17
    _spark(fig, [0.19, SY, 0.16, SH], x[sl], [tr["z"][m, c2][sl]], ["#9E9E9E"], [0.4])
    _spark(fig, [0.405, SY, 0.16, SH], x[sl], [tr["z"][m, c8][sl]], ["#9E9E9E"], [0.4])
    m0 = (tr["t"] == 0) & np.isfinite(tr["score"])
    _spark(fig, [0.62, SY, 0.155, SH], tk[m0][sl], [tr["z"][m0, c8][sl]], ["#9E9E9E"], [0.4], ylim=(-5, 9))
    _spark(fig, [0.828, SY, 0.15, SH], x[sl],
           [tr["sm"][m, 0, c8][sl], tr["sm"][m, 1, c8][sl], tr["sm"][m, 2, c8][sl]],
           ["#BDBDBD", C_MID, C_S], [0.4, 0.6, 0.8], ylim=(-4, 8))
    RY, RH = 0.13, 0.20
    _spark(fig, [0.828, RY, 0.15, RH], x[sl], [tr["sm"][m, 2, c8][sl], tr["r"][m, c8][sl]],
           [C_S, C_R], [0.7, 0.9], steps=[False, True], ylim=(-4, 8))
    _spark(fig, [0.62, RY, 0.155, RH], x[sl], [(tr["sm"][m, 1, c8] - tr["r"][m, c8])[sl]],
           [C_R], [0.6], ylim=(-1, 9))
    _spark(fig, [0.405, RY, 0.16, RH], x[sl], [tr["score"][m][sl], np.ones(m.sum())[sl]],
           [C_R, "0.2"], [0.5, 0.6], styles=["-", ":"], ylim=(-0.2, 2.6))
    fail = (tk >= 0.975) & (tr["alarm"] == 1)
    joint = tr["alarm_col"][fail] % 6 + 1
    kind = np.where(tr["alarm_col"][fail] >= 6, "peer", "raw")
    ob = fig.add_axes([0.205, RY + 0.02, 0.145, RH - 0.03])
    for k, (lab, colr) in enumerate((("peer", C_R), ("raw", "#9E9E9E"))):
        cnt = [int(((joint == j) & (kind == lab)).sum()) for j in range(1, 7)]
        bott = None if k == 0 else [int(((joint == j) & (kind == "peer")).sum()) for j in range(1, 7)]
        ob.bar(range(1, 7), cnt, bottom=bott, color=colr, width=0.7, label=lab)
    ob.set_xticks(range(1, 7), [f"J{j}" for j in range(1, 7)], fontsize=5.5)
    ob.tick_params(axis="y", labelsize=5.5, length=1.5)
    ob.tick_params(axis="x", length=0)
    ob.set_ylabel("alarms", fontsize=5.5, labelpad=1)
    ob.legend(fontsize=5.2, frameon=False, loc="upper right", handlelength=0.8)
    for sp in ("top", "right"):
        ob.spines[sp].set_visible(False)
    savefig(fig, "method")
    n_fail, n_j3 = int(fail.sum()), int((joint == 3).sum())
    CAPTIONS["method"] = (
        "RATCHET-2X. Per cycle, one dissipation indicator per joint is computed from torque and speed and "
        "oriented so that wear raises it. Peer contrasts (each joint minus the median of the others) are added, "
        "giving 12 columns that separate whole-robot changes from single-joint ones. Each column is "
        "standardised per task and smoothed at three time scales. The reference r is the running minimum of the "
        "slow smoother, so it follows harmless decreases but never follows wear. The statistic compares each "
        "smoother with r in white-noise units; per-column thresholds h_c are set by a block bootstrap of healthy "
        "calibration data with a family-wise false-alarm level of 0.05 over the deployment horizon. An alarm "
        "names the column with the largest normalised statistic (a peer column names one joint; a raw column "
        "points to a whole-robot change) and re-arms every smoother and the reference at the mid level. "
        "Insets are the real run of the mechanism figure (ME-AD family 1, seed 0): operation 1100's raw joint-3 "
        "indicator and its peer contrast; the same peer contrast on operation 1050, whose own task state is "
        "kept apart; the three smoothers; the slow smoother with r; the gap m^mid - r; the alarm statistic with "
        f"its threshold. Output: the joint named by each of the {n_fail} alarms in the failure files "
        f"(all 8 operations), {n_j3} of them joint 3, split into peer and raw columns.")


MASK_ROWS = [
    ("E1f1_mid", "ae", "finetune", "AE, fine-tune"),
    ("E1f1_mid", "ae", "adabn", "AE, AdaBN"),
    ("E1f1_mid", "ae", "conformal_adaptive", "AE, adaptive conformal threshold"),
    ("E1f1_mid", "vae", "finetune", "VAE, fine-tune"),
    ("E1f1_mid", "vae", "adabn", "VAE, AdaBN"),
    ("E1f1_mid", "iforest", "finetune", "Isolation Forest, refit"),
    ("E1f1_mid", "iforest", "conformal_adaptive", "Isolation Forest, adaptive conformal"),
    ("E1f1_mvtflow", "mvtflow", "finetune", "MVT-Flow, fine-tune"),
    ("E1f1_moment", "moment", "finetune_head", "MOMENT, head fine-tune"),
    ("E1f1_moment", "moment", "finetune_online", "MOMENT, online fine-tune"),
    ("E1f1_candi", "mlp", "candi", "CANDI"),
    ("E1f1_m2n2", "mlp", "m2n2", "M2N2"),
    ("E1f1_w1acas", "ttm", "w1acas", "W1-ACAS"),
]


def fig_masking() -> None:
    per = {s: pd.read_csv(MET / f"{s}_per_run.csv") for s in {r[0] for r in MASK_ROWS}}
    rows = []
    for src, det, strat, lab in MASK_ROWS:
        d = per[src]
        ad = d[(d.detector == det) & (d.strategy == strat)].sort_values("seed")
        fr = d[(d.detector == det) & (d.strategy == "frozen")].sort_values("seed")
        assert len(ad) == len(fr) == 5, (src, det, strat)
        rows.append(dict(label=lab, rise_f=fr.rise_slow_frozen.to_numpy(), rise_a=ad.rise_slow_adaptive.to_numpy(),
                         rate_f=100 * fr.alarm_rate_slow.to_numpy(), rate_a=100 * ad.alarm_rate_slow.to_numpy(),
                         miss_a=int(ad.missed.sum()), miss_f=int(fr.missed.sum())))
    n = len(rows)
    y = np.arange(n)[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 92 * MM), sharey=True,
                               gridspec_kw={"width_ratios": [1, 1], "wspace": 0.06})
    for ax, kf, ka, xl in ((a, "rise_f", "rise_a", "Score rise in the slow-wear phase (z)"),
                           (b, "rate_f", "rate_a", "Alarm rate in the slow-wear phase (%)")):
        for yi, r in zip(y, rows):
            f, s = np.median(r[kf]), np.median(r[ka])
            ax.plot([f, s], [yi, yi], color="0.65", lw=0.9, zorder=1)
            ax.scatter(r[kf], np.full(5, yi + 0.17), s=5, color=C_F, alpha=0.35, lw=0, zorder=2)
            ax.scatter(r[ka], np.full(5, yi - 0.17), s=5, color=C_S, alpha=0.45, lw=0, zorder=2)
            ax.scatter([f], [yi], s=26, color=C_F, zorder=3, marker="o")
            ax.scatter([s], [yi], s=26, color=C_S, zorder=3, marker="s")
        ax.set_xlabel(xl)
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
    a.axvline(0, color="0.4", lw=0.6)
    b.set_xscale("symlog", linthresh=1.0, linscale=0.6)
    b.set_xlim(-0.05, 100)
    b.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
    a.set_yticks(y, [r["label"] for r in rows])
    a.tick_params(axis="y", length=0)
    b.tick_params(axis="y", length=0)
    for yi, r in zip(y, rows):
        worse = r["miss_a"] > r["miss_f"]
        b.text(1.03, yi, f"{r['miss_f']} → {r['miss_a']}", transform=b.get_yaxis_transform(), va="center",
               fontsize=6.5, color=C_S if worse else "0.35", fontweight="bold" if worse else "normal")
    b.text(1.03, n - 0.35, "failure\nmissed (of 5)\nfrozen → upd.", transform=b.get_yaxis_transform(),
           va="bottom", fontsize=6.0)
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker="o", color=C_F, ls=""), Line2D([], [], marker="s", color=C_S, ls="")],
             ["frozen (same detector, no updates)", "self-updating"], loc="lower left", frameon=False,
             bbox_to_anchor=(0.0, 1.0), ncol=2)
    panel(a, "a", x=-0.02, y=1.08)
    panel(b, "b", x=-0.02, y=1.08)
    fig.subplots_adjust(left=0.235, right=0.885, top=0.88, bottom=0.12)
    savefig(fig, "masking")
    drop = [r for r in rows if np.median(r["rate_a"]) <= 0.5 * np.median(r["rate_f"]) and np.median(r["rate_f"]) > 0]
    CAPTIONS["masking"] = (
        "Fault masking across detectors on real gearbox wear (ME-AD family 1, 5 seeds each). For each detector "
        "the self-updating variant (blue squares) is compared with the same detector without updates (black "
        "circles); large markers are medians, small dots are seeds. (a) Rise of the standardised anomaly score "
        "over the slow-wear phase (time key 0.80-0.966). (b) Fraction of slow-wear cycles that raise an alarm "
        "(symmetric-log axis); the right column gives how many of the 5 seeds miss the final failure, frozen "
        f"then self-updating (bold where updating makes it worse: {sum(r['miss_a'] > r['miss_f'] for r in rows)} "
        f"cases). Updating at least halves the median slow-wear alarm rate in {len(drop)} of {n} cases. Adaptive conformal "
        "thresholds leave the scores unchanged (a) and mask at the threshold (b). Frozen MOMENT does not respond "
        "to the slow wear and misses the failure in every seed, so there is little to mask; head fine-tuning "
        "lets it catch the failure late. W1-ACAS is the exception: its frozen score falls during the slow-wear "
        "phase and misses the failure, and its update both raises the slow-wear score and catches the failure.")


def _fn() -> pd.DataFrame:
    return pd.read_csv(MET / "final_numbers.csv")


def _parse_med_ci(s: str):
    import re
    m = re.match(r"\s*(\d+)/(\d+),\s*([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]", s)
    assert m, s
    return int(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5])


BENCH = [
    ("global ramp, no task changes", "global ramps, no tasks: RATCHET-2X", "global ramps, no tasks: frozen"),
    ("global ramp, task changes", "global ramps, tasks: RATCHET-2X", "global ramps, tasks: frozen"),
    ("harmless 2-SD dip, then wear", "persistent 2-SD dip, then wear: RATCHET-2X", "persistent 2-SD dip, then wear: frozen"),
    ("harmless 6-SD excursion, then wear", "6-SD excursion, then wear: RATCHET-2X", "6-SD excursion, then wear: frozen"),
    ("wear on one joint", "local wear, one joint (60): RATCHET-2X", "local wear: frozen"),
    ("wear on 2-3 joints", "wear on 2-3 joints (50): RATCHET-2X", "wear on 2-3 joints (50): frozen"),
]


def fig_benchmarks() -> None:
    fn = _fn().set_index("item")["value"]
    cells = pd.read_csv(MET / "E30_cells.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 72 * MM), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
    y = np.arange(len(BENCH))[::-1]
    txt = []
    for yi, (lab, kr, kf) in zip(y, BENCH):
        dr, nr, mr, lr, hr = _parse_med_ci(fn[kr])
        df, nf, mf, lf, hf = _parse_med_ci(fn[kf])
        a.plot([lf, hf], [yi + 0.14] * 2, color=C_F, lw=1.0)
        a.plot([lr, hr], [yi - 0.14] * 2, color=C_R, lw=1.0)
        a.plot(mf, yi + 0.14, "o", color=C_F, ms=4.5)
        a.plot(mr, yi - 0.14, "s", color=C_R, ms=4.5)
        a.text(1.02, yi, f"{dr}/{nr}", transform=a.get_yaxis_transform(), va="center", fontsize=6.5, color="0.3")
        txt.append((lab, mr, mf))
    a.set_yticks(y, [t[0] for t in BENCH])
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Detection delay after wear onset (cycles)\nmedian and 95% CI over streams")
    a.set_xlim(0, 500)
    a.grid(axis="x", color="0.92", lw=0.5)
    a.set_axisbelow(True)
    a.text(1.02, len(BENCH) - 0.45, "detected", transform=a.get_yaxis_transform(), fontsize=6.2, va="bottom")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker="o", color=C_F), Line2D([], [], marker="s", color=C_R)],
             ["frozen", "RATCHET-2X"], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False)
    panel(a, "a", x=-0.6, y=1.04)

    for cond, ls, mk, lab in (("notask", "-", "o", "no task changes"), ("tasks", "--", "^", "task changes")):
        c = cells[(cells.monitor == "RATCHET-2X") & (cells.cond == cond)].sort_values("slope")
        b.plot(c.slope, c.frozen, ls=ls, marker=mk, color=C_F, ms=3.5, lw=0.9, label=f"frozen, {lab}")
        b.plot(c.slope, c.x, ls=ls, marker=mk, color=C_R, ms=3.5, lw=0.9, label=f"RATCHET-2X, {lab}",
               mfc="white" if cond == "tasks" else C_R)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("Ramp slope (calibration SD per cycle)")
    b.set_ylabel("Median delay (cycles)")
    b.legend([Line2D([], [], color=C_F, lw=1.2), Line2D([], [], color=C_R, lw=1.2), Line2D([], [], color="0.4", ls="-", marker="o", ms=3), Line2D([], [], color="0.4", ls="--", marker="^", ms=3)],
             ["frozen", "RATCHET-2X", "no task changes", "task changes"], frameon=False, fontsize=6.2, loc="upper right")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    b.yaxis.set_major_formatter(ScalarFormatter()); b.yaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([50, 100, 200, 400])
    b.grid(color="0.92", lw=0.5, which="both")
    b.set_axisbelow(True)
    panel(b, "b", x=-0.22, y=1.04)
    fig.subplots_adjust(left=0.235, right=0.97, top=0.88, bottom=0.2)
    savefig(fig, "benchmarks")
    nt = cells[(cells.monitor == "RATCHET-2X") & (cells.cond == "notask")].sort_values("slope")
    tk_ = cells[(cells.monitor == "RATCHET-2X") & (cells.cond == "tasks")].sort_values("slope")
    n_e30 = int(nt.n.iloc[0])
    CAPTIONS["benchmarks"] = (
        "Detection delay on voraus-AD robot data with injected friction wear (frozen protocol and seeds as "
        "in notes/final_numbers.md). (a) Median delay with 95% CI; the right column is streams detected / streams "
        "run, for RATCHET-2X. "
        + "; ".join(f"{l}: {r:g} vs {f:g} cycles" for l, r, f in txt)
        + " (RATCHET-2X vs frozen). RATCHET-2X is faster after a harmless dip or excursion and on wear of one or "
        "a few joints, and no faster on global ramps with task changes. "
        f"(b) Fresh streams not used in development (E30, {n_e30} streams per point): median delay against ramp "
        "slope. Without task changes the paired delay ratio RATCHET-2X / frozen is "
        + ", ".join(f"{r:.2f}" for r in nt.ratio) + " from the slowest to the fastest ramp; with task changes it is "
        + ", ".join(f"{r:.2f}" for r in tk_.ratio) + ", i.e. no faster than frozen.")


DET_NAME = {"ae": "AE", "vae": "VAE", "iforest": "Isolation Forest", "mvtflow": "MVT-Flow", "moment": "MOMENT",
            "moment_norevin": "MOMENT (no RevIN)", "candi": "CANDI", "m2n2": "M2N2", "w1acas": "W1-ACAS"}


def fig_matched() -> None:
    mp = pd.read_csv(MET / "E29_matched_phys.csv")
    cur = pd.read_csv(MET / "E31_curve.csv")
    cur = cur[cur.monitor == "ratchet2_ra"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 68 * MM), gridspec_kw={"width_ratios": [0.8, 1.2], "wspace": 0.75})
    fams = [("f1", "family 1\n(ME-AD)"), ("f2", "family 2\n(ME-AD)")]
    for i, (fam, lab) in enumerate(fams):
        d = mp[mp.family == fam].sort_values("seed")
        assert d.matched.all() and (d.det == 1).all() and (d.frozen_det == 1).all()
        for _, r in d.iterrows():
            jit = (r.seed - 2) * 0.05
            a.plot([i - 0.18 + jit, i + 0.18 + jit], [r.frozen_delay, r.delay], color="0.75", lw=0.6, zorder=1)
        a.scatter(i - 0.18 + (d.seed - 2) * 0.05, d.frozen_delay, s=12, color=C_F, zorder=2, marker="o")
        a.scatter(i + 0.18 + (d.seed - 2) * 0.05, d.delay, s=12, color=C_R, zorder=2, marker="s")
        a.text(i, 1.0, f"{int(np.median(d.delay))} vs {int(np.median(d.frozen_delay))}", transform=a.get_xaxis_transform(),
               ha="center", va="bottom", fontsize=6.4)
    a.set_xticks([0, 1], [l for _, l in fams])
    a.set_xlim(-0.6, 1.6)
    a.set_ylim(0, 260)
    a.set_ylabel("Delay to the first failure-file alarm\n(cycles), at matched false alarms")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker="o", color=C_F, ls=""), Line2D([], [], marker="s", color=C_R, ls="")],
             ["frozen", "RATCHET-2X"], frameon=False, loc="upper left", fontsize=6.4)
    panel(a, "a", x=-0.3, y=1.08)

    order = [("E1f1", k) for k in ["ae", "vae", "iforest", "mvtflow", "moment", "moment_norevin", "candi", "m2n2",
                                    "w1acas"]] + [("E4", "ae"), ("E4", "iforest")]
    y = np.arange(len(order))[::-1]
    wins, labs = [], []
    for yi, (g, det) in zip(y, order):
        c = cur[(cur.group == g) & (cur.detector == det)].sort_values("c_frozen")
        assert len(c) == 13, (g, det)
        for xi, (_, r) in enumerate(c.iterrows()):
            if not r.matched:
                fc, ec = "white", "0.6"
            elif r.win:
                fc, ec = C_R, C_R
            else:
                fc, ec = C_F, C_F
            b.scatter(xi, yi, s=22, marker="s", facecolor=fc, edgecolor=ec, lw=0.6)
        wins.append(int(c.win.sum()))
        b.text(13.2, yi, f"{wins[-1]}/13", va="center", fontsize=6.4)
        labs.append(f"{DET_NAME[det]}" + (" (synthetic ramp)" if g == "E4" else ""))
    cs = sorted(cur.c_frozen.unique())
    b.set_xticks(range(13), [f"{v:g}" for v in cs], fontsize=6.0)
    b.set_yticks(y, labs)
    b.tick_params(axis="y", length=0)
    b.set_xlim(-0.7, 14.4)
    b.set_xlabel("Frozen threshold (multiple of its calibrated value)")
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.legend([Line2D([], [], marker="s", color=C_R, ls=""), Line2D([], [], marker="s", color=C_F, ls=""),
              Line2D([], [], marker="s", mfc="white", mec="0.6", ls="")],
             ["no slower than frozen", "slower", "FA rate not matched"],
             frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.1, 1.0), fontsize=6.2, handletextpad=0.2,
             columnspacing=1.0)
    panel(b, "b", x=-0.48, y=1.08)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.86, bottom=0.2)
    savefig(fig, "matched")
    f1 = mp[mp.family == "f1"]
    f2 = mp[mp.family == "f2"]
    tot = sum(wins[:9])
    CAPTIONS["matched"] = (
        "Delay at equal false-alarm rates. (a) Real gearbox wear (ME-AD), physical indicators: for each seed the "
        "RATCHET-2X threshold is set so that its false-alarm rate on the reference window is no higher than the "
        "frozen detector's at its calibrated threshold (matched in "
        f"{int(f1.matched.sum())}/5 and {int(f2.matched.sum())}/5 seeds); lines join the same seed. Median delay "
        f"{int(np.median(f1.delay))} vs {int(np.median(f1.frozen_delay))} cycles (family 1) and "
        f"{int(np.median(f2.delay))} vs {int(np.median(f2.frozen_delay))} cycles (family 2). "
        "(b) RATCHET-2 run on the anomaly-score stream of each learned detector instead of on physical indicators "
        "(E31, ME-AD family 1 and the synthetic-ramp benchmark E4). Each square is one frozen operating point; "
        "RATCHET's threshold is matched to its false-alarm rate, and the square is vermilion if RATCHET is then no "
        "slower than frozen. On ME-AD family 1 this holds at "
        f"{tot} of {9 * 13} operating points over the nine detectors: run on a learned detector's score, RATCHET "
        "rarely beats the same score with a fixed threshold. The gain comes from the physical, per-joint "
        "indicators, not from the reference rule alone.")


def fig_localisation() -> None:
    import final_numbers as FN
    J = FN.J
    conf = np.zeros((6, 6), int)
    peer = np.zeros((6, 6), int)
    for j in range(1, 7):
        for k in range(10):
            for c in FN.cells(f"E29_E12_local_j{j}", k):
                col = FN.first_post(f"E29_E12_local_j{j}", k, c)[0]
                assert col >= 0
                conf[j - 1, col % J] += 1
                peer[j - 1, col % J] += int(col >= J)
    sets = ["1-2", "3-4", "5-6", "1-2-3", "4-5-6"]
    multi = np.zeros((len(sets), 6), int)
    for i, s in enumerate(sets):
        for k in range(10):
            for c in FN.cells(f"FIN_E20_wear_{s}", k):
                col = FN.first_post(f"FIN_E20_wear_{s}", k, c)[0]
                if col >= 0:
                    multi[i, col % J] += 1
    glo = [FN.first_post("E29_E2LFR", k, c)[0] for k in range(10) for c in FN.cells("E29_E2LFR", k)]
    g_raw, g_peer, g_n = sum(0 <= c < J for c in glo), sum(c >= J for c in glo), len(glo)

    fig = plt.figure(figsize=(W2, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 0.55], wspace=0.55, left=0.09, right=0.98, top=0.84, bottom=0.2)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("w2r", ["#FFFFFF", C_R])
    a.imshow(conf, cmap=cm, vmin=0, vmax=10)
    for i in range(6):
        for jj in range(6):
            if conf[i, jj]:
                a.text(jj, i, f"{conf[i, jj]}", ha="center", va="center", fontsize=6.8,
                       color="white" if conf[i, jj] > 6 else "black")
    a.set_xticks(range(6), [f"J{i}" for i in range(1, 7)])
    a.set_yticks(range(6), [f"J{i}" for i in range(1, 7)])
    a.set_xlabel("Joint named by the first alarm")
    a.set_ylabel("Worn joint")
    a.set_title(f"wear on one joint: {np.trace(conf)}/{conf.sum()} named\n({peer.sum()} on peer columns)",
                fontsize=6.8)
    panel(a, "a", x=-0.38, y=1.17)

    worn = [{int(v) - 1 for v in s.split("-")} for s in sets]
    a.tick_params(length=0)
    for i, s in enumerate(sets):
        for jj in range(6):
            isw = jj in worn[i]
            b.add_patch(plt.Rectangle((jj - 0.45, i - 0.45), 0.9, 0.9, fc="#FBE3D3" if isw else "white",
                                      ec=C_R if isw else "0.85", lw=0.6))
            if multi[i, jj]:
                b.text(jj, i, f"{multi[i, jj]}", ha="center", va="center", fontsize=6.8,
                       color=C_R if isw else "black", fontweight="bold" if isw else "normal")
    b.set_xlim(-0.6, 5.6)
    b.set_ylim(len(sets) - 0.4, -0.6)
    b.set_xticks(range(6), [f"J{i}" for i in range(1, 7)])
    b.set_yticks(range(len(sets)), [f"J{s.replace('-', ', J')}" for s in sets])
    b.tick_params(length=0)
    for s_ in b.spines.values():
        s_.set_visible(False)
    b.set_xlabel("Joint named by the first alarm")
    b.set_ylabel("Worn joints")
    n_ok = sum(multi[i, list(worn[i])].sum() for i in range(len(sets)))
    b.set_title(f"wear on 2-3 joints: a worn joint named\nin {n_ok}/{multi.sum()} (shaded = worn)", fontsize=6.8)
    panel(b, "b", x=-0.42, y=1.17)

    c.bar([0, 1], [g_raw, g_peer], color=["0.55", C_R], width=0.6)
    for x_, v in ((0, g_raw), (1, g_peer)):
        c.text(x_, v + 1.5, str(v), ha="center", fontsize=6.8)
    c.set_xticks([0, 1], ["raw\n(robot)", "peer\n(joint)"])
    c.set_ylabel("Streams")
    c.set_ylim(0, g_n * 1.12)
    c.set_title(f"whole-robot ramps ({g_n}):\ncolumn of first alarm", fontsize=6.8)
    panel(c, "c", x=-0.75, y=1.17)
    savefig(fig, "localisation")
    CAPTIONS["localisation"] = (
        "Which joint RATCHET-2X names (voraus-AD with injected wear, first alarm after onset). "
        f"(a) Wear on one joint, 10 streams per joint: the worn joint is named in {np.trace(conf)} of {conf.sum()} "
        f"streams, {peer.sum()} of them by its peer-contrast column (Tier 1). "
        f"(b) Wear on two or three joints at once, 10 streams per set: the first alarm names one of the worn joints "
        f"in {n_ok} of {multi.sum()} streams. "
        f"(c) Wear that raises every joint together: the first alarm is on a raw column (Tier 2: whole robot) in "
        f"{g_raw} of {g_n} streams, as intended, since peer contrasts cancel a common change.")


FIGS = {"localisation": fig_localisation,"matched": fig_matched,"method": fig_method, "mechanism": fig_mechanism, "masking": fig_masking, "benchmarks": fig_benchmarks}


def write_captions() -> None:
    p = FIG / "RATCHET_CAPTIONS.md"
    old = {}
    if p.exists():
        cur = None
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                cur = line[3:].strip()
            elif cur and line.strip():
                old[cur] = line.strip()
    old.update(CAPTIONS)
    body = ["# RATCHET figure captions", "",
            "Generated by `scripts/make_ratchet_figures.py` from the frozen results; numbers are computed, "
            "not typed.", ""]
    for k in FIGS:
        if k in old:
            body += [f"## {k}", "", old[k], ""]
    p.write_text("\n".join(body), encoding="utf-8")


def main(names: list[str]) -> int:
    for n in names or list(FIGS):
        FIGS[n]()
    write_captions()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
