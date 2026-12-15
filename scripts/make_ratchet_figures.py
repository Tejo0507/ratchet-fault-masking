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
from matplotlib import font_manager as _fm
_FONT_DIR = REPO / "assets" / "fonts"
for _f in _FONT_DIR.glob("SourceSans3-*.ttf"):
    _fm.fontManager.addfont(str(_f))
FONT = "Source Sans 3" if any(_FONT_DIR.glob("SourceSans3-*.ttf")) else "Arial"
FS_TITLE, FS_BODY, FS_TICK, FS_SMALL = 8.5, 8.0, 7.5, 6.5
if FONT == "Source Sans 3":
    import matplotlib.text as _mtext
    _orig_ls = _mtext.Text.set_linespacing
    _mtext.Text.set_linespacing = lambda self, s: _orig_ls(self, 0.8 * s if isinstance(s, (int, float)) else s)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "Arial", "DejaVu Sans"],
    "font.size": FS_BODY, "axes.labelsize": FS_BODY, "axes.titlesize": FS_TITLE, "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK, "legend.fontsize": FS_TICK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "axes.labelpad": 3, "legend.handlelength": 1.8, "legend.columnspacing": 1.4,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold", "mathtext.sf": FONT, "mathtext.default": "it",
})
C_R, C_F, C_S, C_G = "#009E73", "#000000", "#0072B2", "#7F7F7F"
C_MID = "#CC79A7"
PH_REF, PH_SLOW, PH_FAIL = "#E8E8E8", "#D6E6F2", "#EBCFE0"
CAPTIONS: dict[str, str] = {}


def savefig(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"ratchet_{name}.png", dpi=300)
    fig.savefig(FIG / f"ratchet_{name}.pdf")
    plt.close(fig)
    print("wrote", f"ratchet_{name}")


def title(ax, letter: str, text: str, x=0.0) -> None:
    ax.set_title(f"$\\mathbf{{({letter})}}$  {text}", loc="left", fontsize=FS_TITLE, pad=6, x=x)


def panel(ax, letter: str, x=-0.07, y=1.02) -> None:
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left",
            fontsize=FS_TITLE)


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

    fig, axs = plt.subplots(3, 1, figsize=(W2, 130 * MM), sharex=True,
                            gridspec_kw={"height_ratios": [1.25, 1, 0.9], "hspace": 0.42})
    a, b, d = axs
    for ax in axs:
        shade_phases(ax)
        ax.grid(axis="y", color="0.9", lw=0.5)
        ax.set_axisbelow(True)
    a.plot(x, z, color="#BDBDBD", lw=0.35, zorder=1, label="per-cycle value")
    a.plot(x, mid, color=C_MID, lw=0.7, zorder=2, label="current level (25-cycle average)")
    a.axhline(0, color=C_F, lw=0.9, ls=(0, (4, 2)), zorder=3, label="frozen reference (never updated)")
    a.plot(x, slow, color=C_S, lw=1.1, zorder=4, label="self-updating reference")
    a.step(x, r, where="post", color=C_R, lw=1.4, zorder=5, label="RATCHET reference $r$ (one-way)")
    a.set_ylabel("Joint 3 vs others (SD)")
    a.set_ylim(-4.2, 8.5)
    title(a, "a", "The self-updating reference follows the wear; RATCHET's one-way reference holds")

    b.axhline(0, color="0.5", lw=0.5)
    b.plot(x, mid - 0.0, color=C_F, lw=0.9, ls=(0, (4, 2)))
    b.plot(x, mid - slow, color=C_S, lw=1.0)
    b.plot(x, mid - r, color=C_R, lw=1.2)
    b.set_ylabel("Gap to reference (SD)")
    b.set_ylim(-3, 8.5)
    title(b, "b", "During slow wear the RATCHET gap is larger; the self-updating gap stays near zero")

    d.plot(x, sc, color=C_R, lw=0.6)
    d.axhline(1.0, color="0.2", lw=0.7, ls=":")
    d.text(0.012, 1.07, "alarm threshold", fontsize=FS_SMALL, va="bottom", color="0.2")
    j3 = al & np.isin(acol, [2, 8])
    oth = al & ~np.isin(acol, [2, 8])
    d.plot(x[j3], np.full(j3.sum(), -0.25), "|", color=C_R, ms=6, mew=1.0, label="alarm naming joint 3")
    d.plot(x[oth], np.full(oth.sum(), -0.25), "|", color=C_G, ms=6, mew=1.0, label="alarm naming another joint")
    d.set_ylim(-0.55, 2.6)
    d.set_ylabel("Alarm statistic")
    d.set_xlabel("Progress through the run-to-failure campaign (fraction)")
    d.set_xlim(0, 1)
    title(d, "c", "Alarms: joint 3 is named in the failure files; earlier alarms name other joints")
    for lab, xx in (("reference window", 0.65), ("slow wear", 0.883)):
        a.text(xx, 8.2, lab, ha="center", va="top", fontsize=FS_SMALL, color="0.25")
    a.text(0.9875, 8.2, "failure", ha="center", va="top", fontsize=FS_SMALL, color="0.25", rotation=90)
    h1, l1 = a.get_legend_handles_labels()
    h2, l2 = d.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.095)
    savefig(fig, "mechanism")

    sw = (x >= 0.80) & (x < 0.966)
    ref = (x >= 0.50) & (x < 0.80)
    n_al, n_j3 = int(al.sum()), int(j3.sum())
    frozen_ref = float(np.median(mid[ref]))
    CAPTIONS["mechanism"] = (
        "RATCHET-2X on real gearbox wear (ME-AD family 1, operation 1100, seed 0; the frozen E29 run, "
        "replayed to record its internal state, with all alarms and alarm columns identical to the stored run). "
        "(a) The joint-3 peer-contrast column: per-cycle indicator (grey), its mid smoother (purple), the frozen "
        "reference (dashed), a two-way reference that follows the slow smoother (blue), and RATCHET's one-way "
        "reference r (green). The indicator first drifts down (harmless); r follows it down and then holds, "
        "while the slow smoother rises with the wear. Upward steps of r are re-arms at alarms. "
        "(b) The gap between the current level and each reference: the two-way gap stays near zero during the "
        f"slow-wear phase (masking), the RATCHET gap grows. Over the slow-wear phase the median gap is "
        f"{np.median((mid - slow)[sw]):.2f} z (two-way) against {np.median((mid - r)[sw]):.2f} z (RATCHET). "
        "The frozen gap is negative for most of the stream because the indicator drifted down harmlessly after "
        f"calibration (median {frozen_ref:.2f} z in the reference window), so wear must first climb back to the "
        "calibration level before a frozen detector responds; the one-way reference starts from the lower level. "
        f"(c) The RATCHET-2X alarm statistic over all 12 columns of this operation; {n_al} alarms on this "
        f"operation, {n_j3} of them naming joint 3. Shading: reference window (grey), slow wear (blue), failure "
        "files (pink).")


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
        ax.text(px + off[k][0], py + off[k][1], f"J{k}", fontsize=7.0, ha="center", va="center", zorder=4,
                color=C_R if worn else "0.1", fontweight="bold" if worn else "normal")
    ex = pts[-1]
    ax.plot([ex[0], ex[0] + 0.2, ex[0] + 0.2], [ex[1], ex[1] - 0.1, ex[1] - 0.35], color="0.4", lw=1.3, zorder=2)
    ax.plot([ex[0], ex[0] - 0.05, ex[0] - 0.05], [ex[1], ex[1] - 0.2, ex[1] - 0.42], color="0.4", lw=1.3, zorder=2)
    ax.set_xlim(-0.8, 2.9)
    ax.set_ylim(-0.1, 2.5)
    ax.text(1.05, -0.12, "worn gearbox: J3", ha="center", va="top", fontsize=7.0, color=C_R)


UR5_PNG = FIG / "ur5_render.png"


def _robot_img(fig, rect, png):
    img = plt.imread(png)
    h, w = img.shape[:2]
    ax = fig.add_axes(rect)
    ax.imshow(img, extent=(0, w, h, 0), interpolation="lanczos")
    ax.set_xlim(-40, w + 40)
    ax.set_ylim(h + 40, -40)
    ax.set_aspect("equal")
    ax.axis("off")
    lab = {"J1": ((640, 1450), (1150, 1620)), "J2": ((110, 1560), (150, 1900)),
           "J3": ((520, 420), (900, 700)), "J4-J6\n(wrist)": ((1560, 330), (1350, 820))}
    for t, ((px, py), (tx, ty)) in lab.items():
        worn = t == "J3"
        col = C_R if worn else "0.15"
        ax.annotate(t, (px, py), (tx, ty), fontsize=7.0, ha="center", va="center", color=col,
                    fontweight="bold" if worn else "normal", linespacing=1.0,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1, shrinkB=0))
    ax.add_patch(Circle((440, 300), 230, fc="none", ec=C_R, lw=1.4, zorder=5))
    return ax


def _mbox(ax, x0, y0, x1, y1, fc="white", ec="0.25", lw=0.8, ls="-", z=2, r=1.2):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def _cells(ax, x0, y0, colors, w=2.2, h=2.6):
    for i, c in enumerate(colors):
        ax.add_patch(plt.Rectangle((x0 + i * w, y0), w, h, fc=c, ec="0.35", lw=0.4, zorder=5))


def _line(ax, pts, color="0.2", lw=0.9, ls="-", head=True, z=4):
    pts = np.asarray(pts, float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>" if head else "-", mutation_scale=7,
                                 color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=z))


def fig_method() -> None:
    W, H = 180, 112
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    T, B, S = 7.8, 6.6, 6.3
    RAW, PEER = "#BDBDBD", "#9FD6C2"
    CAL = dict(color="0.45", lw=0.8, ls=(0, (3, 2)))
    RE = dict(color=C_R, lw=1.0, ls=(0, (4, 1.5)))

    def head(x, y, t):
        ax.text(x, y, t, ha="center", va="top", fontsize=T, fontweight="bold", zorder=3)

    _mbox(ax, 30, 83, 178, 110, fc="#F4F4F4", ec="0.55", lw=0.7, ls=(0, (4, 2)), z=0, r=2)
    ax.text(32, 109.0, "Offline calibration", fontsize=T, fontweight="bold", va="top", color="0.3")
    ax.text(58.5, 109.0, "healthy cycles, once", fontsize=S, va="top", color="0.4", style="italic")
    _mbox(ax, 30, 3, 178, 79, fc="#F4FAF7", ec="0.55", lw=0.7, ls=(0, (4, 2)), z=0, r=2)
    ax.text(32, 77.3, "Online monitoring", fontsize=T, fontweight="bold", va="top", color="0.3")
    ax.text(32, 74.2, "every cycle $t$; state kept per task $k$", fontsize=S, va="top", color="0.4",
            style="italic")

    if UR5_PNG.exists():
        _robot_img(fig, [0.0, 0.385, 0.168, 0.305], UR5_PNG)
    else:
        _robot(fig, [0.004, 0.40, 0.15, 0.26])
    ax.text(14.5, 43.0, "UR5 six-axis arm\nper cycle: joint torque $\\tau_j$,\nspeed $\\omega_j$, task id $k$",
            ha="center", va="top", fontsize=S, linespacing=1.3)

    cx, cy = 86, 96.5
    ax.add_patch(plt.Rectangle((cx - 7, cy - 5), 14, 10, fc="white", ec="none", zorder=2))
    ax.add_patch(matplotlib.patches.Ellipse((cx, cy + 5), 14, 3, fc="white", ec="0.3", lw=0.7, zorder=3))
    ax.add_patch(matplotlib.patches.Arc((cx, cy - 5), 14, 3, theta1=180, theta2=360, color="0.3", lw=0.7, zorder=3))
    for xx in (cx - 7, cx + 7):
        ax.plot([xx, xx], [cy - 5, cy + 5], color="0.3", lw=0.7, zorder=3)
    ax.text(cx, cy - 0.6, "healthy\ncycles", ha="center", va="center", fontsize=S, zorder=4)
    _mbox(ax, 36, 86, 74, 105)
    head(55, 103.3, "Threshold calibration")
    ax.text(55, 99.8, "block bootstrap of the online\nloop on healthy runs:\n$h_c$ per column, family-wise\n"
            "$\\beta$ = 0.05 over horizon $T$", ha="center", va="top", fontsize=B, zorder=3, linespacing=1.12)
    _mbox(ax, 98, 86, 140, 105)
    head(119, 103.3, "Per-task statistics")
    ax.text(119, 99.8, "mean $\\mu_{k}$ and sd $\\sigma_{k}$ of every\nindicator and column,\nseparately for "
            "each task $k$", ha="center", va="top", fontsize=B, zorder=3, linespacing=1.12)
    _line(ax, [(cx - 7, 96), (74, 96)])
    _line(ax, [(cx + 7, 96), (98, 96)])

    YA0, YA1 = 47, 70
    for x0, x1 in ((34, 63), (70, 108), (114, 140), (146, 176)):
        _mbox(ax, x0, YA0, x1, YA1)
    head(48.5, YA1 - 1.6, "Joint indicators")
    ax.text(48.5, 65.2, "dissipation $h_{tj}$\nfrom $\\tau_j$, $\\omega_j$; rises\nwith friction", ha="center",
            va="top", fontsize=B, linespacing=1.25)
    _cells(ax, 48.5 - 6.6, 50, [RAW, RAW, C_R, RAW, RAW, RAW])
    ax.text(48.5, 53.6, "$h_t \\in \\mathbb{R}^6$", ha="center", va="bottom", fontsize=S)
    head(89, YA1 - 1.6, "Peer contrast")
    ax.text(89, 65.2, "$z_{tj} = (h_{tj}-\\mu_{kj})/\\sigma_{kj}$\n$d_{tj} = z_{tj} - \\mathrm{median}_{i\\neq j}\\,"
            "z_{ti}$", ha="center", va="top", fontsize=B, linespacing=1.45)
    _cells(ax, 89 - 13.2, 50, [RAW] * 6 + [PEER] * 6)
    ax.text(89 - 6.6, 53.6, "raw $h$", ha="center", va="bottom", fontsize=S)
    ax.text(89 + 6.6, 53.6, "peer $d$", ha="center", va="bottom", fontsize=S)
    head(127, YA1 - 1.6, "Standardise")
    ax.text(127, 65.2, "$x_{tc} = (\\cdot - \\mu_{kc})/\\sigma_{kc}$\n12 columns $c$", ha="center", va="top",
            fontsize=B, linespacing=1.45)
    _cells(ax, 127 - 10.8, 50, [RAW] * 6 + [PEER] * 6, w=1.8)
    ax.text(127, 53.6, "$x_t \\in \\mathbb{R}^{12}$", ha="center", va="bottom", fontsize=S)
    head(161, YA1 - 1.6, "Smoother bank")
    for i, (span, lab, col) in enumerate(((5, "f", "0.55"), (25, "mid", C_MID), (100, "s", C_S))):
        yy = 61.5 - i * 4.6
        _mbox(ax, 149, yy - 1.7, 162, yy + 1.7, fc="white", ec=col, lw=0.8, z=3, r=0.6)
        ax.text(155.5, yy, f"EWMA {span}", ha="center", va="center", fontsize=S, zorder=4)
        _line(ax, [(162, yy), (165.5, yy)], color=col, lw=0.8)
        ax.text(166, yy, f"$m^{{{lab}}}_{{tc}}$", ha="left", va="center", fontsize=B, color=col)
        _line(ax, [(147.2, yy), (149, yy)], lw=0.8)
    ax.plot([147.2, 147.2], [61.5 - 2 * 4.6, 61.5], color="0.2", lw=0.8, zorder=3)
    _line(ax, [(25.5, 58.5), (34, 58.5)])
    _line(ax, [(63, 58.5), (70, 58.5)])
    _line(ax, [(108, 58.5), (114, 58.5)])
    _line(ax, [(140, 56.9), (147.2, 56.9)], head=False)

    _line(ax, [(110, 87), (110, 76), (89, 76), (89, 70)], **CAL)
    _line(ax, [(127, 87), (127, 70)], **CAL)
    ax.text(128, 80.5, "$\\mu_k$, $\\sigma_k$", fontsize=S, color="0.35", va="center")
    _line(ax, [(55, 87), (55, 81), (66.5, 81), (66.5, 38)], **CAL)
    ax.text(65.8, 79.2, "$h_c$", fontsize=S, color="0.35", ha="right", va="center")

    YB0, YB1 = 13, 38
    _mbox(ax, 140, YB0, 176, YB1, fc="#DCF0E9", ec=C_R, lw=1.2)
    head(158, YB1 - 1.6, "One-way reference")
    ax.text(158, 31.3, "$r_{tc} = \\min(r_{t-1,c},\\, m^{s}_{tc})$", ha="center", va="center", fontsize=B,
            zorder=3)
    ax.text(158, 28.4, "follows falls, holds on rises", ha="center", va="center",
            fontsize=S, color=C_R, style="italic", zorder=3)
    mx, my = 152, 21.5
    ax.add_patch(Circle((mx, my), 3.3, fc="white", ec=C_R, lw=1.0, zorder=4))
    ax.text(mx, my, "min", ha="center", va="center", fontsize=S, fontweight="bold", zorder=5)
    _mbox(ax, 162, 15.5, 170, 21.5, fc="white", ec="0.3", lw=0.8, z=4, r=0.5)
    ax.text(166, 18.5, "$z^{-1}$", ha="center", va="center", fontsize=B, zorder=5)
    _line(ax, [(171.6, 52.3), (173.5, 52.3), (173.5, my), (mx + 3.3, my)], color=C_S, lw=0.9)
    ax.text(174.3, 44, "$m^{s}$", fontsize=S, color=C_S, ha="left", va="center")
    _line(ax, [(mx + 2.3, my - 2.3), (158, 18.5), (162, 18.5)], lw=0.8)
    _line(ax, [(170, 18.5), (171.5, 18.5), (171.5, 14.6), (148, 14.6), (148, my - 1.8), (mx - 2.8, my - 1.8)],
          lw=0.8)
    ax.text(147.4, 17.2, "$r_{t-1}$", fontsize=S, ha="right", va="center")
    _line(ax, [(mx - 3.3, my + 1.2), (134, my + 1.2)])
    ax.text(137.5, my + 1.9, "$r_t$", fontsize=S, ha="center", va="bottom")

    _mbox(ax, 98, YB0, 134, YB1)
    head(116, YB1 - 1.6, "Statistic")
    ax.text(116, 29.0, "$S_{tc}$ = max$_\\kappa$ $\\dfrac{m^{\\kappa}_{tc}-r_{tc}}{\\sigma_{\\kappa}}$",
            ha="center", va="center", fontsize=B + 0.4)
    ax.text(116, 19.0, "$\\kappa \\in$ {f, mid, s};  $\\sigma_\\kappa = \\sqrt{a_\\kappa/(2-a_\\kappa)}$,\nsd of an "
            "EWMA of unit\nwhite noise", ha="center", va="center", fontsize=S, linespacing=1.3)
    _line(ax, [(146, 49.0), (146, 43), (124, 43), (124, YB1)])
    ax.text(125, 40.5, "$m^{f}, m^{mid}, m^{s}$", fontsize=S, ha="left", va="center")

    _mbox(ax, 64, YB0, 92, YB1)
    head(78, YB1 - 1.6, "Decision")
    ax.text(78, 30.2, "$R_t$ = max$_c$ $S_{tc}/h_c$", ha="center", va="center", fontsize=B)
    dx, dy = 78, 20.5
    ax.add_patch(Polygon([(dx - 6, dy), (dx, dy + 4), (dx + 6, dy), (dx, dy - 4)], closed=True, fc="#F2F2F2",
                         ec="0.25", lw=0.8, zorder=4))
    ax.text(dx, dy, "$R_t > 1$?", ha="center", va="center", fontsize=S, zorder=5)
    _line(ax, [(98, 25.5), (92, 25.5)])
    _line(ax, [(dx - 6, dy), (58, dy)])
    ax.text(61.2, dy + 0.7, "yes", fontsize=S, ha="center", va="bottom")

    _mbox(ax, 34, YB0, 58, YB1)
    head(46, YB1 - 1.6, "Alarm output")
    ax.text(46, 32.0, "$c^*$ = arg max$_c$ $S_{tc}/h_c$\njoint $j$ = $c^*$ mod 6", ha="center", va="top",
            fontsize=B, linespacing=1.45)
    _cells(ax, 36, 18.0, [PEER], w=2.6)
    ax.text(39.6, 19.3, "peer: Tier 1, joint $j$", fontsize=S, va="center")
    _cells(ax, 36, 14.4, [RAW], w=2.6)
    ax.text(39.6, 15.7, "raw: Tier 2, robot", fontsize=S, va="center")

    _line(ax, [(dx, dy - 4), (dx, 7.5), (177, 7.5), (177, 73.0), (173.5, 73.0), (173.5, 70.2)], **RE)
    _line(ax, [(158, 7.5), (158, YB0)], **RE)
    ax.text(118, 6.7, "re-arm on alarm: $m^{f}$, $m^{s}$, $r \\leftarrow m^{mid}$ (every column of task $k$)",
            fontsize=B, color=C_R, ha="center", va="top")

    lx, ly = 2, 30
    for i, (lab, kw) in enumerate((("per-cycle data", dict(color="0.2", lw=0.9)),
                                   ("calibration parameter", CAL), ("re-arm on alarm", RE))):
        yy = ly - i * 4.2
        ax.plot([lx, lx + 6], [yy, yy], **kw)
        ax.text(lx + 7, yy, lab, fontsize=S, va="center")
    for i, (lab, c) in enumerate((("raw column", RAW), ("peer column", PEER), ("worn joint", C_R))):
        yy = ly - (3 + i) * 4.2
        ax.add_patch(plt.Rectangle((lx + 1.8, yy - 1.2), 2.4, 2.4, fc=c, ec="0.35", lw=0.4))
        ax.text(lx + 7, yy, lab, fontsize=S, va="center")
    savefig(fig, "method_block")
    CAPTIONS["method_block"] = (
        "RATCHET-2X. Offline, from healthy cycles only: per-task means and standard deviations, and per-column "
        "thresholds h_c from a block bootstrap of the online loop, set for a family-wise false-alarm level of "
        "0.05 over the deployment horizon. Online, per cycle t of task k: a friction-dissipation indicator per "
        "joint is computed from joint torque and speed; peer contrasts (each standardised joint minus the median "
        "of the others) are appended, so a change shared by all joints cancels in the peer columns; the 12 "
        "columns are standardised per task and smoothed by three EWMAs (spans 5, 25, 100). The one-way reference "
        "r is a register updated as the minimum of its last value and the slow smoother: it follows harmless "
        "decreases and holds when the level rises, so slow wear is not absorbed into it. The statistic is the "
        "largest smoother-minus-reference gap in white-noise units; an alarm is raised when any column exceeds "
        "its threshold, and the column names a joint (peer column, Tier 1) or a whole-robot change (raw column, "
        "Tier 2). At each alarm every smoother and the reference are re-armed at the mid smoother. Each task "
        "keeps its own smoothers and reference. The arm is a UR5 (the robot of the NIST dataset) rendered from "
        "the manufacturer's CAD meshes (Universal Robots ur_description, BSD-3-Clause); the circled joint J3 marks "
        "where wear is illustrated.")


KR16_PNG = FIG / "kr16_render.png"


def _panel_box(ax, x0, y0, x1, y1, num, title, sub=None, fc="#F7F7F7", ec="0.6", ls="-"):
    _mbox(ax, x0, y0, x1, y1, fc=fc, ec=ec, lw=0.7, ls=ls, z=0, r=2.2)
    if num:
        ax.add_patch(Circle((x0 + 4.2, y1 - 4.2), 2.3, fc="0.2", ec="none", zorder=3))
        ax.text(x0 + 4.2, y1 - 4.25, num, ha="center", va="center", color="white", fontsize=7.5,
                fontweight="bold", zorder=4)
    ax.text(x0 + (8 if num else 3), y1 - 4.2, title, ha="left", va="center", fontsize=8.5,
            fontweight="bold", zorder=3)
    if sub:
        ax.text(x0 + (8 if num else 3), y1 - 8.3, sub, ha="left", va="center", fontsize=6.8, color="0.35",
                zorder=3)


def fig_architecture() -> None:
    W, H = 180, 100
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def sub_ax(x0, y0, x1, y1):
        return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])

    tr, L = trace(), labels_f1().set_index("cycle_id")
    tk = L.loc[tr["cid"], "time_key"].to_numpy()
    m = (tr["t"] == 4) & np.isfinite(tr["score"])
    x = tk[m]
    cols = list(tr["cols"])
    mid_all = tr["sm"][m, 1, :]

    TOP0, TOP1 = 33, 97
    P = [(2, 40), (45, 89), (94, 137), (142, 178)]
    _panel_box(ax, *P[0][:1], TOP0, P[0][1], TOP1, "1", "Robot signals", "torque $\\tau_j$, speed $\\omega_j$, task $k$")
    _panel_box(ax, P[1][0], TOP0, P[1][1], TOP1, "2", "Joint wear indicators", "friction per joint, peer contrast")
    _panel_box(ax, P[2][0], TOP0, P[2][1], TOP1, "3", "One-way reference", "the RATCHET step",
               fc="#E9F5F0", ec=C_R)
    _panel_box(ax, P[3][0], TOP0, P[3][1], TOP1, "4", "Calibrated alarm", "names the worn joint")
    for (a0, a1), (b0, b1) in zip(P[:-1], P[1:]):
        _line(ax, [(a1 + 0.3, 64), (b0 - 0.3, 64)], lw=1.2)

    if UR5_PNG.exists():
        r1 = sub_ax(3, 50, 21.5, 87)
        r1.imshow(plt.imread(UR5_PNG)); r1.axis("off")
    if KR16_PNG.exists():
        r2 = sub_ax(20.5, 50, 39.5, 85)
        r2.imshow(plt.imread(KR16_PNG)); r2.axis("off")
    ax.text(12, 48.2, "UR5", ha="center", va="top", fontsize=7.0)
    ax.text(29.5, 48.2, "KUKA KR16", ha="center", va="top", fontsize=7.0)
    ax.text(21, 39.5, "six joints, one value\nper joint and cycle", ha="center", va="center", fontsize=6.8,
            color="0.3", linespacing=1.15)

    hb = [1.0, 1.15, 2.05, 0.95, 0.85, 1.1]
    bx0, by0, bw, sy = 50.0, 62.5, 4.6, 6.2
    med = float(np.median([v for j, v in enumerate(hb) if j != 2]))
    ax.text(48, 84.5, "friction indicator $h_j$ (rises with wear)", fontsize=6.8, va="center")
    for j, v in enumerate(hb):
        worn = j == 2
        ax.add_patch(plt.Rectangle((bx0 + j * bw + 0.5, by0), bw - 1.0, v * sy, fc=C_R if worn else "#BDBDBD",
                                   ec="none", zorder=3))
        ax.text(bx0 + j * bw + bw / 2, by0 - 1.4, f"J{j + 1}", ha="center", va="top", fontsize=6.5,
                color=C_R if worn else "0.3", fontweight="bold" if worn else "normal")
    ax.plot([bx0, bx0 + 6 * bw], [by0, by0], color="0.4", lw=0.5, zorder=3)
    ax.plot([bx0, bx0 + 6 * bw], [by0 + med * sy] * 2, color="0.2", lw=0.6, ls=(0, (2, 1.2)), zorder=4)
    ax.text(bx0 + 6 * bw + 0.8, by0 + med * sy, "median of\nthe others", fontsize=6.5, va="center",
            color="0.25", linespacing=1.05)
    xa = bx0 + 2 * bw + bw / 2
    ax.add_patch(FancyArrowPatch((xa + 3.0, by0 + med * sy), (xa + 3.0, by0 + hb[2] * sy), arrowstyle="<|-|>",
                                 mutation_scale=4.5, color="0.1", lw=0.6, zorder=5))
    ax.text(xa + 3.8, by0 + (med + hb[2]) / 2 * sy, "$d_3$", fontsize=7.0, va="center", zorder=5)
    ax.text(67, 55.0, "$d_j = z_j - \\mathrm{median}_{i\\neq j}\\, z_i$", ha="center", va="center", fontsize=7.0)
    ax.text(67, 51.2, "a change in all joints cancels in $d$", ha="center", va="center", fontsize=6.5,
            color="0.35", style="italic")
    ax.text(48, 46.6, "12 columns per cycle:", fontsize=6.8, va="center")
    for i in range(12):
        ax.add_patch(plt.Rectangle((51 + i * 2.95, 38.0), 2.95, 2.9, fc="#BDBDBD" if i < 6 else "#9FD6C2",
                                   ec="0.35", lw=0.35, zorder=3))
    ax.text(51 + 3 * 2.95, 41.6, "raw $h$", ha="center", va="bottom", fontsize=6.5, color="0.3")
    ax.text(51 + 9 * 2.95, 41.6, "peer $d$", ha="center", va="bottom", fontsize=6.5, color="0.3")
    c3 = cols.index(8)
    mid, slow, r = tr["sm"][m, 1, c3], tr["sm"][m, 2, c3], tr["r"][m, c3]
    p3 = sub_ax(97, 46, 135, 81)
    p3.axvspan(0.80, 0.966, color=PH_SLOW, lw=0, zorder=0)
    p3.plot(x, mid, color=C_MID, lw=0.6, zorder=2)
    p3.plot(x, slow, color=C_S, lw=1.0, zorder=3)
    p3.step(x, r, where="post", color=C_R, lw=1.4, zorder=4)
    p3.set_xlim(0.45, 0.97)
    p3.set_ylim(-3.9, 0.6)
    p3.set_xticks([]); p3.set_yticks([])
    for s in p3.spines.values():
        s.set_visible(True); s.set_linewidth(0.4); s.set_color("0.5")
    p3.text(0.885, 0.45, "slow wear", ha="center", va="top", fontsize=6.5, color="0.3")
    p3.text(0.47, -0.55, "level", color=C_MID, fontsize=6.8, va="center")
    p3.annotate("self-updating reference\nfollows the wear", (0.93, slow[np.searchsorted(x, 0.93)]),
                (0.66, 0.15), fontsize=6.5, color=C_S, ha="center", va="top", linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color=C_S, lw=0.5))
    p3.annotate("one-way reference $r$\nholds, so the gap grows", (0.84, r[np.searchsorted(x, 0.84)]),
                (0.62, -3.35), fontsize=6.5, color=C_R, ha="center", va="center", linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color=C_R, lw=0.5))
    ax.text(115.5, 40.6, "$r_t = \\min(r_{t-1},\\, m^{s}_t)$", ha="center", va="center", fontsize=7.5,
            color=C_R)
    ax.text(115.5, 36.3, "follows falls, holds on rises", ha="center", va="center", fontsize=6.8,
            color="0.35", style="italic")

    sc, al, acol = tr["score"][m], tr["alarm"][m] == 1, tr["alarm_col"][m]
    p4 = sub_ax(145, 60, 176, 81)
    p4.plot(x, sc, color=C_R, lw=0.5)
    p4.axhline(1, color="0.15", lw=0.6, ls=":")
    j3 = al & np.isin(acol, [2, 8])
    p4.plot(x[j3], np.full(j3.sum(), 1.55), "v", color=C_R, ms=2.6)
    p4.set_xlim(0.45, 1.0); p4.set_ylim(0, 1.75)
    p4.set_xticks([]); p4.set_yticks([])
    for s in p4.spines.values():
        s.set_visible(True); s.set_linewidth(0.4); s.set_color("0.5")
    p4.text(0.46, 1.04, "threshold", fontsize=6.5, va="bottom", color="0.2")
    p4.text(0.955, 1.55, "alarms on J3", fontsize=6.5, va="center", ha="right", color=C_R)
    ax.text(160, 56.5, "alarm names a joint", ha="center", va="center", fontsize=6.8)
    for j in range(6):
        cx = 147.5 + j * 5.0
        worn = j == 2
        ax.add_patch(Circle((cx, 51), 1.9, fc=C_R if worn else "white", ec=C_R if worn else "0.45", lw=0.6,
                            zorder=3))
        ax.text(cx, 51, f"{j + 1}", ha="center", va="center", fontsize=6.5, color="white" if worn else "0.3",
                fontweight="bold" if worn else "normal", zorder=4)
    ax.text(160, 45.0, "peer column: one joint (Tier 1)\nraw column: whole robot (Tier 2)",
            ha="center", va="center", fontsize=6.5, color="0.3", linespacing=1.2)
    ax.text(160, 38.2, "family-wise false-alarm\nrate 5 %", ha="center", va="center", fontsize=6.5,
            color="0.3", linespacing=1.2)

    RE = dict(color=C_R, lw=0.9, ls=(0, (3, 1.5)))
    _line(ax, [(150, TOP0), (150, 30.8), (124, 30.8), (124, TOP0 - 0.2)], **RE)
    ax.text(137, 30.3, "re-arm on alarm", ha="center", va="top", fontsize=6.8, color=C_R)

    _panel_box(ax, 45, 3, 178, 27, None, "Offline calibration", None, fc="white", ec="0.55", ls=(0, (4, 2)))
    ax.text(100, 22.8, "healthy cycles only, once", fontsize=6.8, color="0.4", style="italic", va="center")
    _mbox(ax, 50, 6, 98, 18, fc="#F7F7F7", ec="0.5", lw=0.6)
    ax.text(74, 12, "per-task mean and sd of every column\n($\\mu_k$, $\\sigma_k$): makes tasks comparable",
            ha="center", va="center", fontsize=6.8, linespacing=1.25)
    _mbox(ax, 120, 6, 175, 18, fc="#F7F7F7", ec="0.5", lw=0.6)
    ax.text(147.5, 12, "block bootstrap of the whole loop\nthreshold $h_c$ per column",
            ha="center", va="center", fontsize=6.8, linespacing=1.25)
    CAL = dict(color="0.45", lw=0.7, ls=(0, (2.5, 1.5)))
    _line(ax, [(74, 18), (74, TOP0 - 0.2)], **CAL)
    _line(ax, [(166, 18), (166, TOP0 - 0.2)], **CAL)

    _panel_box(ax, 2, 3, 40, 27, None, "Evidence", None, fc="white", ec="0.55")
    ax.text(4, 19.5, "real wear: gearbox campaigns\n(ME-AD), KUKA KR16 wear test\n"
                     "no fault: NIST UR5\nsynthetic wear: voraus-AD", fontsize=7.0, va="top", linespacing=1.3,
            color="0.2")

    savefig(fig, "architecture")
    CAPTIONS["architecture"] = (
        "RATCHET-2X at a glance. (1) Each cycle gives the torque and speed of the six joints and the task "
        "being run. (2) A friction indicator is computed per joint (bars are illustrative); a peer contrast (the joint minus the median "
        "of the others) separates wear on one joint from changes shared by all joints. (3) The key step: a "
        "one-way reference r that can move down but not up. A self-updating reference (blue) follows slow wear "
        "and hides it; r (green) holds, so the gap between the current level (purple) and r grows with the wear. "
        "(4) The gap, in units calibrated per column, raises an alarm at a threshold set for a family-wise "
        "false-alarm rate of 5%; the alarm names a joint (Tier 1) or the whole robot (Tier 2), and re-arms the "
        "reference. Offline, healthy cycles alone give the per-task statistics and the thresholds. The curves in "
        "(3) and (4) are the real run on gearbox wear (ME-AD family 1, operation 1100, joint-3 peer column, "
        "seed 0); in (4) the alarms naming joint 3 fall in the failure files. Robots are "
        "rendered from the manufacturers' CAD meshes (Universal Robots ur_description, BSD-3-Clause; ROS-"
        "Industrial kuka_experimental, KR16-2 model, drawn in grey).")


MASK_ROWS = [
    ("E1f1_mid", "ae", "finetune", "AE, fine-tune"),
    ("E1f1_mid", "ae", "adabn", "AE, AdaBN"),
    ("E1f1_mid", "ae", "conformal_adaptive", "AE, adaptive threshold"),
    ("E1f1_mid", "vae", "finetune", "VAE, fine-tune"),
    ("E1f1_mid", "vae", "adabn", "VAE, AdaBN"),
    ("E1f1_mid", "iforest", "finetune", "Isolation Forest, refit"),
    ("E1f1_mid", "iforest", "conformal_adaptive", "Isolation Forest, adaptive threshold"),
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
    for ax, kf, ka, xl in ((a, "rise_f", "rise_a", "Change in anomaly score during slow wear (SD)"),
                           (b, "rate_f", "rate_a", "Cycles flagged during slow wear (%)")):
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
               fontsize=7.5, color=C_S if worse else "0.35", fontweight="bold" if worse else "normal")
    b.text(1.03, n - 0.35, "failures missed\n(of 5 seeds)", transform=b.get_yaxis_transform(),
           va="bottom", fontsize=7.0)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker="o", color=C_F, ls=""), Line2D([], [], marker="s", color=C_S, ls="")],
               ["same detector, never updated", "same detector, self-updating (median; dots = seeds)"],
               loc="lower center", frameon=False, ncol=2, bbox_to_anchor=(0.56, 0.0))
    title(a, "a", "Updating often lowers the score")
    title(b, "b", "... and hides most alarms")
    fig.subplots_adjust(left=0.235, right=0.885, top=0.88, bottom=0.2)
    for ax in (a, b):
        for yi in y[::2]:
            ax.axhspan(yi - 0.5, yi + 0.5, color="0.965", lw=0, zorder=0)
        ax.set_ylim(-0.6, n - 0.4)
    savefig(fig, "masking")
    drop = [r for r in rows if np.median(r["rate_a"]) <= 0.5 * np.median(r["rate_f"]) and np.median(r["rate_f"]) > 0]
    CAPTIONS["masking"] = (
        "Fault masking across detectors on real gearbox wear (ME-AD family 1, 5 seeds each). For each detector "
        "the self-updating variant (blue squares) is compared with the same detector without updates (black "
        "circles); large markers are medians, small dots are seeds. (a) Rise of the standardised anomaly score "
        "over the slow-wear phase (campaign progress 0.80-0.966). (b) Fraction of slow-wear cycles that raise an alarm "
        "(symmetric-log axis); the right column gives how many of the 5 seeds miss the final failure, never updated "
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
        a.text(1.02, yi, f"{dr}/{nr}", transform=a.get_yaxis_transform(), va="center", fontsize=7.5, color="0.3")
        txt.append((lab, mr, mf))
    a.set_yticks(y, [t[0] for t in BENCH])
    a.tick_params(axis="y", length=0)
    a.set_xlabel("Detection delay (cycles after wear starts)")
    a.set_xlim(0, 500)
    a.grid(axis="x", color="0.92", lw=0.5)
    a.set_axisbelow(True)
    a.text(1.02, len(BENCH) - 0.45, "detected /\nstreams", transform=a.get_yaxis_transform(), fontsize=7.0, va="bottom")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker="o", color=C_F), Line2D([], [], marker="s", color=C_R)],
             ["frozen (never updated)", "RATCHET-2X (median, 95% CI)"], loc="upper left", bbox_to_anchor=(-0.55, -0.17), ncol=2, frameon=False)
    title(a, "a", "Synthetic wear: lower median delay in 5 of 6 settings", x=-0.62)

    for cond, ls, mk, lab in (("notask", "-", "o", "no task changes"), ("tasks", "--", "^", "task changes")):
        c = cells[(cells.monitor == "RATCHET-2X") & (cells.cond == cond)].sort_values("slope")
        b.plot(c.slope, c.frozen, ls=ls, marker=mk, color=C_F, ms=3.5, lw=0.9, label=f"frozen, {lab}")
        b.plot(c.slope, c.x, ls=ls, marker=mk, color=C_R, ms=3.5, lw=0.9, label=f"RATCHET-2X, {lab}",
               mfc="white" if cond == "tasks" else C_R)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("Wear speed (healthy SD per cycle)")
    b.set_ylabel("Median delay (cycles)")
    b.legend([Line2D([], [], color=C_F, lw=1.2), Line2D([], [], color=C_R, lw=1.2), Line2D([], [], color="0.4", ls="-", marker="o", ms=3), Line2D([], [], color="0.4", ls="--", marker="^", ms=3)],
             ["frozen", "RATCHET-2X", "no task changes", "task changes"], frameon=False, fontsize=7.0, loc="upper right")
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    b.yaxis.set_major_formatter(ScalarFormatter()); b.yaxis.set_minor_formatter(NullFormatter())
    b.set_yticks([50, 100, 200, 400])
    b.grid(color="0.92", lw=0.5, which="both")
    b.set_axisbelow(True)
    title(b, "b", "Plain ramps: about the same", x=-0.22)
    fig.subplots_adjust(left=0.235, right=0.97, top=0.88, bottom=0.26)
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
    fams = [("f1", "campaign\nfamily 1"), ("f2", "campaign\nfamily 2")]
    for i, (fam, lab) in enumerate(fams):
        d = mp[mp.family == fam].sort_values("seed")
        assert d.matched.all() and (d.det == 1).all() and (d.frozen_det == 1).all()
        for _, r in d.iterrows():
            jit = (r.seed - 2) * 0.05
            a.plot([i - 0.18 + jit, i + 0.18 + jit], [r.frozen_delay, r.delay], color="0.75", lw=0.6, zorder=1)
        a.scatter(i - 0.18 + (d.seed - 2) * 0.05, d.frozen_delay, s=12, color=C_F, zorder=2, marker="o")
        a.scatter(i + 0.18 + (d.seed - 2) * 0.05, d.delay, s=12, color=C_R, zorder=2, marker="s")
        a.text(i, (100 if fam == "f1" else 115), f"median\n{int(np.median(d.delay))} vs {int(np.median(d.frozen_delay))}",
               ha="center", va="bottom", fontsize=7.5)
    a.set_xticks([0, 1], [l for _, l in fams])
    a.set_xlim(-0.6, 1.6)
    a.set_ylim(0, 260)
    a.set_ylabel("Detection delay (cycles)")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], marker="o", color=C_F, ls=""), Line2D([], [], marker="s", color=C_R, ls="")],
             ["frozen", "RATCHET-2X"], frameon=False, loc="lower right", fontsize=7.5)
    title(a, "a", "Real wear, equal false alarms", x=-0.42)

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
        b.text(13.2, yi, f"{wins[-1]}/13", va="center", fontsize=7.5)
        labs.append(f"{DET_NAME[det]}" + (" (synthetic ramp)" if g == "E4" else ""))
    cs = sorted(cur.c_frozen.unique())
    b.set_xticks(range(13), [f"{v:g}" for v in cs], fontsize=7.0)
    b.set_yticks(y, labs)
    b.tick_params(axis="y", length=0)
    b.set_xlim(-0.7, 14.4)
    b.set_xlabel("Threshold of the never-updated detector (× calibrated value)")
    for s in ("top", "right", "left"):
        b.spines[s].set_visible(False)
    b.legend([Line2D([], [], marker="s", color=C_R, ls=""), Line2D([], [], marker="s", color=C_F, ls=""),
              Line2D([], [], marker="s", mfc="white", mec="0.6", ls="")],
             ["RATCHET no slower", "RATCHET slower", "false-alarm rates not matchable"],
             frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(-0.55, -0.2), fontsize=7.0, handletextpad=0.2,
             columnspacing=1.0)
    title(b, "b", "On learned-detector scores, RATCHET rarely wins", x=-0.55)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.86, bottom=0.27)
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
        "RATCHET's threshold is matched to its false-alarm rate, and the square is green if RATCHET is then no "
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
                a.text(jj, i, f"{conf[i, jj]}", ha="center", va="center", fontsize=7.5,
                       color="white" if conf[i, jj] > 6 else "black")
    a.set_xticks(range(6), [f"J{i}" for i in range(1, 7)])
    a.set_yticks(range(6), [f"J{i}" for i in range(1, 7)])
    a.set_xlabel("Joint named by the alarm")
    a.set_ylabel("Worn joint")
    a.set_title(f"$\\bf{{(a)}}$  One worn joint: named in {np.trace(conf)}/{conf.sum()}", loc="left", x=-0.3,
                fontsize=8.0)


    worn = [{int(v) - 1 for v in s.split("-")} for s in sets]
    a.tick_params(length=0)
    for i, s in enumerate(sets):
        for jj in range(6):
            isw = jj in worn[i]
            b.add_patch(plt.Rectangle((jj - 0.45, i - 0.45), 0.9, 0.9, fc="#D5EEE5" if isw else "white",
                                      ec=C_R if isw else "0.85", lw=0.6))
            if multi[i, jj]:
                b.text(jj, i, f"{multi[i, jj]}", ha="center", va="center", fontsize=7.5,
                       color=C_R if isw else "black", fontweight="bold" if isw else "normal")
    b.set_xlim(-0.6, 5.6)
    b.set_ylim(len(sets) - 0.4, -0.6)
    b.set_xticks(range(6), [f"J{i}" for i in range(1, 7)])
    b.set_yticks(range(len(sets)), [f"J{s.replace('-', ', J')}" for s in sets])
    b.tick_params(length=0)
    for s_ in b.spines.values():
        s_.set_visible(False)
    b.set_xlabel("Joint named by the alarm")
    b.set_ylabel("Worn joints")
    n_ok = sum(multi[i, list(worn[i])].sum() for i in range(len(sets)))
    b.set_title(f"$\\bf{{(b)}}$  2-3 worn joints (shaded): one named in {n_ok}/{multi.sum()}", loc="left", x=-0.35, fontsize=8.0)


    c.bar([0, 1], [g_raw, g_peer], color=["0.55", C_R], width=0.6)
    for x_, v in ((0, g_raw), (1, g_peer)):
        c.text(x_, v + 1.5, str(v), ha="center", fontsize=7.5)
    c.set_xticks([0, 1], ["whole robot\n(raw)", "one joint\n(peer)"])
    c.set_ylabel(f"Streams (of {g_n})")
    c.set_ylim(0, g_n * 1.12)
    c.set_title(f"$\\bf{{(c)}}$  Wear on all joints", loc="left", x=-0.6, fontsize=8.0)

    savefig(fig, "localisation")
    CAPTIONS["localisation"] = (
        "Which joint RATCHET-2X names (voraus-AD with injected wear, first alarm after onset). "
        f"(a) Wear on one joint, 10 streams per joint: the worn joint is named in {np.trace(conf)} of {conf.sum()} "
        f"streams, {peer.sum()} of them by its peer-contrast column (Tier 1). "
        f"(b) Wear on two or three joints at once, 10 streams per set: the first alarm names one of the worn joints "
        f"in {n_ok} of {multi.sum()} streams. "
        f"(c) Wear that raises every joint together: the first alarm is on a raw column (Tier 2: whole robot) in "
        f"{g_raw} of {g_n} streams, as intended, since peer contrasts cancel a common change.")


FIGS = {"localisation": fig_localisation,"matched": fig_matched,"architecture": fig_architecture, "method_block": fig_method, "mechanism": fig_mechanism, "masking": fig_masking, "benchmarks": fig_benchmarks}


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
