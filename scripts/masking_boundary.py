from __future__ import annotations

import argparse
import inspect
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
NOTE = REPO / "notes" / "masking_boundary.md"

ONSET = 120
SEEDS = [0, 1, 2, 3, 4]
OLD_SLOPES = [0.02, 0.01, 0.005, 0.002, 0.001]
EXPS = {"E2": ("E2_ramp", "E2Z_zero", 212), "E2L": ("E2L_ramp", "E2LZ_zero", 1200),
        "E2B": ("E2B_boundary", "E2LZ_zero", 1200), "E2BS": ("E2BS_boundary", "E2Z_zero", 212)}
FIT_EXP = {"E2": "E2", "E2L": "E2L", "E2B": "E2L", "E2BS": "E2"}
ADAPTIVE = {"ae": ["finetune", "finetune_recal", "adabn", "adabn_recal"],
            "iforest": ["finetune", "finetune_recal"]}
G_EDGES = [0, 0.0125, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2, 3, 5, 8,
           12, 18, 25]
GRID = np.exp(np.linspace(np.log(2e-4), np.log(0.05), 241))


def memory_settings():
    from torch import nn
    from fmask.detectors.ae import AEDetector
    from fmask.strategies.adaptive import AdaBNStrategy, FinetuneStrategy

    def dflt(f, k):
        return inspect.signature(f).parameters[k].default
    ae = {k: dflt(AEDetector.__init__, k) for k in ("ft_epochs", "batch_size")}
    mom = nn.BatchNorm1d(4).momentum
    ft = dict(N=dflt(FinetuneStrategy.__init__, "update_every"), W=dflt(FinetuneStrategy.__init__, "window"))
    ab = dict(N=dflt(AdaBNStrategy.__init__, "update_every"), W=dflt(AdaBNStrategy.__init__, "window"))
    return dict(
        adabn=dict(kind="reset", **ab),
        finetune_ae=dict(kind="momentum", momentum=mom, **ae, **ft),
        finetune_iforest=dict(kind="reset", min_cycles=8, **ft),
    )


def mem_key(det, strategy):
    base = strategy.replace("_recal", "")
    return "adabn" if base == "adabn" else f"finetune_{det}"


def n_batches(n, bs):
    return n // bs + (1 if n % bs >= 2 else 0)


def reference_path(D, spec):
    n, N, W = len(D), spec["N"], spec["W"]
    R = np.zeros(n)
    M = 0.0
    for j in range(N, n, N):
        win = D[max(0, j - W):j]
        if spec["kind"] == "reset":
            if len(win) >= spec.get("min_cycles", 2):
                M = float(win.mean())
        else:
            r = (1 - spec["momentum"]) ** (spec["ft_epochs"] * n_batches(len(win), spec["batch_size"]))
            M = r * M + (1 - r) * float(win.mean())
        R[j:j + N] = M
    return R


def lag_range(spec):
    N, W = spec["N"], spec["W"]
    extra = 0.0
    if spec["kind"] == "momentum":
        r = (1 - spec["momentum"]) ** (spec["ft_epochs"] * n_batches(W, spec["batch_size"]))
        extra = N * r / (1 - r)
    lo = (W + 1) / 2 + extra
    return lo, lo + N - 1


def run_csv(folder, cond, slope, det, st, seed):
    sname = f"{cond}_s{slope:g}"
    return CSV / folder / sname / f"core__{det}__{st}__seed{seed}.csv"


@lru_cache(None)
def zero_scores(exp, cond, det, seed):
    return pd.read_csv(run_csv(EXPS[exp][1], cond, 0, det, "frozen", seed)).score.to_numpy()


@lru_cache(None)
def frozen_inputs(exp, cond, det):
    folder, zero, _ = EXPS[exp]
    ds, gs, thr = [], [], {}
    for seed in SEEDS:
        b = zero_scores(exp, cond, det, seed)
        z = pd.read_csv(run_csv(zero, cond, 0, det, "frozen", seed))
        no_al, al = [z.score[z.alarm == 0].max()], [z.score[z.alarm == 1].min()]
        for s in OLD_SLOPES:
            f = pd.read_csv(run_csv(folder, cond, s, det, "frozen", seed))
            lab = pd.read_csv(CSV / folder / f"{cond}_s{s:g}" / "labels.csv")
            d = lab.drift_std.to_numpy()
            ds.append(d[d > 0])
            gs.append((f.score.to_numpy() - b)[d > 0])
            no_al.append(f.score[f.alarm == 0].max())
            al.append(f.score[f.alarm == 1].min())
        lo, hi = np.nanmax(no_al), np.nanmin(al)
        thr[seed] = (lo + hi) / 2
    d, g = np.concatenate(ds), np.concatenate(gs)
    idx = np.digitize(d, G_EDGES[1:-1])
    xc, yc = [0.0], [0.0]
    for k in range(len(G_EDGES) - 1):
        m = idx == k
        if m.sum() >= 20:
            xc.append(float(np.median(d[m])))
            yc.append(float(np.median(g[m])))
    yc = np.maximum.accumulate(np.maximum(yc, 0.0))
    m = d <= 1.0
    a = float((g[m] * d[m] ** 2).sum() / (d[m] ** 4).sum())
    return dict(x=np.array(xc), y=yc, thr=thr, a=a)


def G(fi, d):
    return np.interp(np.abs(d), fi["x"], fi["y"])


def G_inv(fi, v):
    x = np.linspace(0, fi["x"][-1], 200001)
    y = G(fi, x)
    k = np.flatnonzero(y >= v)
    return float(x[k[0]]) if len(k) else float("nan")


def drift(n, s):
    return s * np.maximum(0, np.arange(n) - ONSET).astype(float)


def predict_run(exp, cond, det, strategy, seed, s, mem=None):
    fexp = FIT_EXP[exp]
    fi = frozen_inputs(fexp, cond, det)
    b = zero_scores(exp, cond, det, seed)
    n = len(b)
    D = drift(n, s)
    if strategy == "frozen":
        R = np.zeros(n)
    else:
        R = reference_path(D, (mem or memory_settings())[mem_key(det, strategy)])
    e = D - R
    score = b + G(fi, e)
    thr = fi["thr"][seed] + (G(fi, R) if strategy.endswith("_recal") else 0.0)
    post = np.arange(n) >= ONSET
    hit = np.flatnonzero((score > thr) & post)
    missed = len(hit) == 0
    delay = np.nan if missed else float(hit[0] - ONSET)
    rf = (b + G(fi, D))[post].mean() - b[~post].mean()
    ra = score[post].mean() - b[~post].mean()
    return dict(pred_missed=float(missed), pred_delay=delay, pred_masking=1 - ra / rf,
                e_max=float(e[post].max()))


def boundary(exp, cond, det, strategy, mem=None, grid=GRID):
    frac = np.array([np.mean([predict_run(exp, cond, det, strategy, k, s, mem)["pred_missed"]
                              for k in SEEDS]) for s in grid])
    above = frac >= 0.5
    if not above.any():
        return frac, float("nan"), "none"
    if above.all():
        return frac, float("nan"), "all"
    i = np.flatnonzero(above)[-1]
    return frac, float(np.sqrt(grid[i] * grid[min(i + 1, len(grid) - 1)])), "ok"


def closed_form_s(exp, cond, det, strategy, mem=None):
    fi = frozen_inputs(FIT_EXP[exp], cond, det)
    ms = [fi["thr"][k] - np.median(zero_scores(exp, cond, det, k)[:ONSET]) for k in SEEDS]
    m = float(np.median(ms))
    dstar = G_inv(fi, m)
    spec = (mem or memory_settings())[mem_key(det, strategy)]
    return m, dstar, dstar / lag_range(spec)[1]


def observed(exp):
    p = MET / f"{EXPS[exp][0]}_per_run.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


def all_predictions():
    rows = []
    mem = memory_settings()
    for exp in EXPS:
        obs = observed(exp)
        if obs is None:
            continue
        for (cond, det, st, s), g in obs.groupby(["condition", "detector", "strategy", "slope"]):
            if st not in ADAPTIVE.get(det, []) + ["frozen"]:
                continue
            for _, r in g.iterrows():
                p = predict_run(exp, cond, det, st, int(r.seed), float(s), mem)
                rows.append(dict(exp=exp, condition=cond, detector=det, strategy=st, slope=s,
                                 seed=int(r.seed), obs_missed=r.missed, obs_delay=r.detection_delay,
                                 obs_masking=r.masking_score, **p))
    return pd.DataFrame(rows)


def fmt(x, dp=2):
    return "–" if not np.isfinite(x) else f"{x:.{dp}f}"


def fs(x):
    return "–" if not np.isfinite(x) else f"{x:.4f}"


def confusion(df):
    pm, om = df.pred_missed > 0.5, df.obs_missed > 0.5
    return int((pm & om).sum()), int((pm & ~om).sum()), int((~pm & om).sum()), int((~pm & ~om).sum())


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan"), int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok])[0]), int(ok.sum())


def table_inputs(mem):
    out = ["| strategy (detector) | update rule from the code | lag L of R(t) behind the drift, cycles |",
           "|---|---|---|"]
    desc = {"adabn": "every {N} cycles, BN statistics recomputed on the last {W} cycles",
            "finetune_ae": "every {N} cycles, {ft_epochs} epochs on the last {W} cycles; BN running mean "
                           "moves with momentum {momentum:g} per batch (batch {batch_size})",
            "finetune_iforest": "every {N} cycles, forest refit on the last {W} cycles"}
    s = mem["finetune_ae"]
    r = (1 - s["momentum"]) ** (s["ft_epochs"] * n_batches(s["W"], s["batch_size"]))
    desc["finetune_ae"] += f" ({s['ft_epochs'] * n_batches(s['W'], s['batch_size'])} batches, so {r:.3f} of the old mean is kept)"
    for k in ("adabn", "finetune_ae", "finetune_iforest"):
        lo, hi = lag_range(mem[k])
        out.append(f"| {k.replace('_', ' (') + (')' if '_' in k else '')} | {desc[k].format(**mem[k])} | "
                   f"{lo:.1f} – {hi:.1f} |")
    return "\n".join(out)


def table_frozen_inputs():
    out = ["| exp | condition | detector | thr0 (median of 5 seeds) | median healthy score | margin m | "
           "drift d* = G^-1(m), std | AE fit a in G = a d^2 | slope-0 cycles above thr0 after onset "
           "(min–max over seeds) |", "|---|---|---|---|---|---|---|---|---|"]
    for exp in ("E2", "E2L"):
        for cond in ("notask", "tasks"):
            for det in ("ae", "iforest"):
                fi = frozen_inputs(exp, cond, det)
                thr = float(np.median(list(fi["thr"].values())))
                med = float(np.median([np.median(zero_scores(exp, cond, det, k)[:ONSET]) for k in SEEDS]))
                m, dstar, _ = closed_form_s(exp, cond, det, "finetune")
                nh = [int((zero_scores(exp, cond, det, k)[ONSET:] > fi["thr"][k]).sum()) for k in SEEDS]
                at = f"{fi['a']:.3f}" if det == "ae" else "–"
                out.append(f"| {exp} | {cond} | {det} | {thr:.4f} | {med:.4f} | {m:.4f} | {dstar:.3f} | {at} | "
                           f"{min(nh)}–{max(nh)} |")
    return "\n".join(out)


def table_boundaries(exps, conds, mem):
    out = ["| exp (cycles after onset) | condition | detector | strategy | back-of-envelope s0 = d*/L_max | "
           "predicted boundary s* (>= 3/5 seeds missed below) |", "|---|---|---|---|---|---|"]
    for exp in exps:
        for cond in conds:
            for det, sts in ADAPTIVE.items():
                for st in sts:
                    _, _, s0 = closed_form_s(exp, cond, det, st, mem)
                    _, sb, flag = boundary(exp, cond, det, st, mem)
                    sbt = fs(sb) if flag == "ok" else ("no miss above 0.0002" if flag == "none" else "all missed")
                    s0t = fs(s0) if not st.endswith("_recal") else "(n/a, threshold moves)"
                    out.append(f"| {exp} ({EXPS[exp][2]}) | {cond} | {det} | {st} | {s0t} | {sbt} |")
    return "\n".join(out)


def table_groups(df, exp, cond, det):
    g0 = df[(df.exp == exp) & (df.condition == cond) & (df.detector == det)]
    slopes = sorted(g0.slope.unique(), reverse=True)
    out = ["| strategy | " + " | ".join(f"s={s:g}" for s in slopes) + " |", "|---" * (len(slopes) + 1) + "|"]
    for st in ["frozen"] + ADAPTIVE[det]:
        cells = []
        for s in slopes:
            g = g0[(g0.strategy == st) & (g0.slope == s)]
            if len(g) == 0:
                cells.append("")
                continue
            cells.append(f"{int(g.pred_missed.sum())} / {int(g.obs_missed.sum())}")
        out.append(f"| {st} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_agreement(df, label):
    out = ["| subset | runs | pred missed & obs missed | pred missed, obs detected | pred detected, obs missed | "
           "both detected | run agreement | 'never missed' baseline | groups (>=3/5) agree | "
           "Spearman missed frac (groups) | Spearman masking (runs) | Spearman delay (runs, both detect) |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, sub in label:
        a = sub[sub.strategy != "frozen"]
        if len(a) == 0:
            continue
        tp, fp, fn, tn = confusion(a)
        grp = a.groupby(["exp", "condition", "detector", "strategy", "slope"]).agg(
            p=("pred_missed", "mean"), o=("obs_missed", "mean"))
        gagree = int(((grp.p >= 0.5) == (grp.o >= 0.5)).sum())
        rm, _ = spearman(grp.p, grp.o)
        rk, nk = spearman(a.pred_masking, a.obs_masking)
        both = a[(a.pred_missed == 0) & (a.obs_missed == 0)]
        rd, nd = spearman(both.pred_delay, both.obs_delay)
        out.append(f"| {name} | {len(a)} | {tp} | {fp} | {fn} | {tn} | {(tp + tn) / len(a):.2f} | "
                   f"{(fp + tn) / len(a):.2f} | {gagree}/{len(grp)} | {fmt(rm)} | {fmt(rk)} (n={nk}) | {fmt(rd)} (n={nd}) |")
    return "\n".join(out)


def table_frozen_check(df):
    out = ["| exp | condition | detector | frozen runs | missed pred / obs | median abs delay error, cycles | "
           "Spearman delay |", "|---|---|---|---|---|---|---|"]
    for (exp, cond, det), g in df[df.strategy == "frozen"].groupby(["exp", "condition", "detector"]):
        ok = (g.pred_missed == 0) & (g.obs_missed == 0)
        err = np.abs(g.pred_delay[ok] - g.obs_delay[ok])
        r, _ = spearman(g.pred_delay[ok], g.obs_delay[ok])
        out.append(f"| {exp} | {cond} | {det} | {len(g)} | {int(g.pred_missed.sum())} / {int(g.obs_missed.sum())} "
                   f"| {fmt(float(np.median(err)) if len(err) else np.nan, 1)} | {fmt(r)} |")
    return "\n".join(out)


def table_masking(df, exp, cond, det):
    g0 = df[(df.exp == exp) & (df.condition == cond) & (df.detector == det) & (df.strategy != "frozen")]
    slopes = sorted(g0.slope.unique(), reverse=True)
    out = ["| strategy | " + " | ".join(f"s={s:g}" for s in slopes) + " |", "|---" * (len(slopes) + 1) + "|"]
    for st in ADAPTIVE[det]:
        if st.endswith("_recal"):
            continue
        cells = []
        for s in slopes:
            g = g0[(g0.strategy == st) & (g0.slope == s)]
            cells.append(f"{g.pred_masking.mean():.2f} / {g.obs_masking.mean():.2f}" if len(g) else "")
        out.append(f"| {st} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_delay(df, exp, cond, det):
    g0 = df[(df.exp == exp) & (df.condition == cond) & (df.detector == det)]
    slopes = sorted(g0.slope.unique(), reverse=True)
    out = ["| strategy | " + " | ".join(f"s={s:g}" for s in slopes) + " |", "|---" * (len(slopes) + 1) + "|"]
    for st in ["frozen"] + ADAPTIVE[det]:
        cells = []
        for s in slopes:
            g = g0[(g0.strategy == st) & (g0.slope == s)]
            cells.append(f"{fmt(g.pred_delay.mean(), 0)} / {fmt(g.obs_delay.mean(), 0)}" if len(g) else "")
        out.append(f"| {st} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def frozen_prediction_text(mem):
    out = ["| new run | detector | strategy | predicted boundary s* | predicted missed (of 5) at "
           + ", ".join(f"s={s:g}" for s in NEW_SLOPES) + " |", "|---|---|---|---|---|"]
    for exp, dets in (("E2B", ("ae", "iforest")), ("E2BS", ("ae",))):
        for det in dets:
            for st in ADAPTIVE[det]:
                _, sb, flag = boundary(exp, "notask", det, st, mem)
                ks = [int(sum(predict_run(exp, "notask", det, st, kk, s, mem)["pred_missed"] for kk in SEEDS))
                      for s in NEW_SLOPES]
                sbt = fs(sb) if flag == "ok" else ("no miss predicted" if flag == "none" else flag)
                out.append(f"| {exp} ({EXPS[exp][2]} cyc) | {det} | {st} | {sbt} | "
                           + ", ".join(map(str, ks)) + " |")
    return "\n".join(out)


NEW_SLOPES = [0.0012, 0.0018, 0.0025, 0.003, 0.004, 0.0055]


def make_figure(df, mem, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sts = ADAPTIVE["ae"]
    fig, axes = plt.subplots(2, len(sts), figsize=(3.3 * len(sts), 6.4), sharex=True, sharey=True)
    for i, exp in enumerate(("E2", "E2L")):
        for j, st in enumerate(sts):
            ax = axes[i, j]
            frac, sb, flag = boundary(exp, "notask", "ae", st, mem)
            ax.plot(GRID, frac, color="0.3", lw=1.4, label="predicted (frozen inputs only)")
            if flag == "ok":
                ax.axvline(sb, color="0.3", ls=":", lw=1)
            src = [(exp, "o", "C0", "observed, original slopes (E2 / E2L)"),
                   ({"E2": "E2BS", "E2L": "E2B"}[exp], "s", "C3",
                    "observed, new slopes after the frozen prediction (E2BS / E2B)")]
            for e, mk, c, lab in src:
                g = df[(df.exp == e) & (df.condition == "notask") & (df.detector == "ae") & (df.strategy == st)]
                if len(g):
                    o = g.groupby("slope").obs_missed.mean()
                    ax.plot(o.index, o.values, mk, color=c, ms=6, mfc="none" if mk == "s" else c, mew=1.5, label=lab)
            ax.set_xscale("log")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(alpha=0.3)
            ax.set_title(f"{st} ({exp}, {EXPS[exp][2]} cyc)", fontsize=9)
            if j == 0:
                ax.set_ylabel("missed fraction (5 seeds)")
            if i == 1:
                ax.set_xlabel("ramp slope s (std / cycle)")
    h, lab = [], []
    for ax in axes.ravel():
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle("AE, notask: predicted vs observed missed fraction (dotted line = predicted boundary s*)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def me_ad_check(mem):
    d = CSV / "E1f1_mid"
    lab = pd.read_csv(d / "labels.csv")
    L = lag_range(mem["finetune_ae"])[1]
    rows = []
    for seed in SEEDS:
        f = pd.read_csv(d / f"core__ae__frozen__seed{seed}.csv").merge(
            lab[["cycle_id", "order", "time_key", "label", "op"]], on="cycle_id").sort_values("order")
        thr = (f.score[f.alarm == 0].max() + f.score[f.alarm == 1].min()) / 2
        ref = f[f.label == 0]
        m = thr - ref.score.median()
        cs = f.score - f.op.map(ref.groupby("op").score.median())
        slow = ((f.time_key >= 0.80) & (f.label != 1)).to_numpy()
        fin = (f.label == 1).to_numpy()
        ks = np.polyfit(f.order[slow], cs[slow], 1)[0]
        kf = np.polyfit(f.order[fin], cs[fin], 1)[0]
        rows.append(dict(seed=seed, m=m, k_slow=ks, k_final=kf, L=L, ratio_slow=ks * L / m, ratio_final=kf * L / m))
    r = pd.DataFrame(rows)
    pr = pd.read_csv(MET / "E1f1_mid_per_run.csv")
    obs = {st: int(pr[(pr.detector == "ae") & (pr.strategy == st)].missed.sum()) for st in ("finetune", "finetune_recal")}
    fa = {st: float(pr[(pr.detector == "ae") & (pr.strategy == st)].false_alarms_per_1000_ref.mean())
          for st in ("frozen", "finetune")}
    out = ["| seed | margin m | slow-phase rate k (score / stream cycle) | k L_max / m (slow) | "
           "final-phase rate k | k L_max / m (final) |", "|---|---|---|---|---|---|"]
    for _, x in r.iterrows():
        out.append(f"| {int(x.seed)} | {x.m:.4f} | {x.k_slow:.2e} | {x.ratio_slow:.4f} | {x.k_final:.2e} | "
                   f"{x.ratio_final:.3f} |")
    out.append(f"\nL_max (finetune, AE) = {L:.1f} stream cycles. Observed (E1f1_mid, AE): finetune missed "
               f"{obs['finetune']}/5, finetune_recal missed {obs['finetune_recal']}/5. Reference-window false "
               f"alarms per 1000: frozen {fa['frozen']:.0f}, finetune {fa['finetune']:.1f}.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen-prediction", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    mem = memory_settings()
    if a.frozen_prediction:
        print(frozen_prediction_text(mem))
        return
    df = all_predictions()
    df.to_csv(MET / "masking_boundary_runs.csv", index=False)
    blocks = []
    blocks.append("## T1 memory\n" + table_inputs(mem))
    blocks.append("## T2 frozen inputs\n" + table_frozen_inputs())
    blocks.append("## T3 boundaries\n" + table_boundaries(("E2", "E2L"), ("notask",), mem))
    blocks.append("## T4 frozen check\n" + table_frozen_check(df))
    ins = df[df.exp.isin(["E2", "E2L"])]
    sub = [("E2 + E2L, notask", ins[ins.condition == "notask"]),
           ("E2 notask", ins[(ins.exp == "E2") & (ins.condition == "notask")]),
           ("E2L notask", ins[(ins.exp == "E2L") & (ins.condition == "notask")]),
           ("E2 + E2L notask, ae", ins[(ins.condition == "notask") & (ins.detector == "ae")]),
           ("E2 + E2L notask, iforest", ins[(ins.condition == "notask") & (ins.detector == "iforest")]),
           ("E2 + E2L, tasks", ins[ins.condition == "tasks"])]
    blocks.append("## T5 agreement\n" + table_agreement(ins, sub))
    for exp in [e for e in EXPS if (df.exp == e).any()]:
        for cond in ("notask", "tasks"):
            for det in ADAPTIVE:
                if not ((df.exp == exp) & (df.condition == cond) & (df.detector == det)).any():
                    continue
                blocks.append(f"## T6 missed pred/obs {exp} {cond} {det}\n" + table_groups(df, exp, cond, det))
                if cond == "notask":
                    blocks.append(f"## T7 masking pred/obs {exp} {cond} {det}\n" + table_masking(df, exp, cond, det))
                    blocks.append(f"## T8 delay pred/obs {exp} {cond} {det}\n" + table_delay(df, exp, cond, det))
    if (df.exp == "E2B").any() or (df.exp == "E2BS").any():
        oos = df[df.exp.isin(["E2B", "E2BS"])]
        blocks.append("## T9 out-of-sample agreement\n" + table_agreement(
            oos, [("E2B + E2BS", oos), ("E2B (1200 cyc)", oos[oos.exp == "E2B"]),
                  ("E2BS (212 cyc)", oos[oos.exp == "E2BS"]),
                  ("E2B + E2BS, AE only", oos[oos.detector == "ae"])]))
    blocks.append("## T10 ME-AD post-hoc\n" + me_ad_check(mem))
    diff = 0.0
    for exp in ("E2", "E2L"):
        for cond in ("notask", "tasks"):
            for det in ADAPTIVE:
                for k in SEEDS:
                    f = pd.read_csv(run_csv(EXPS[exp][0], cond, 0.001, det, "frozen", k)).score.to_numpy()
                    diff = max(diff, float(np.abs(zero_scores(exp, cond, det, k)[:ONSET] - f[:ONSET]).max()))
    blocks.append(f"## zero-slope runs vs E2/E2L frozen, pre-onset: max abs difference {diff:.1f}")
    txt = "\n\n".join(blocks)
    print(txt)
    make_figure(df, mem, REPO / "notes" / "masking_boundary.png")
    if a.check:
        note = NOTE.read_text(encoding="utf-8")
        bad = [ln for ln in txt.splitlines() if ln.startswith("|") and ln not in note]
        print(f"\nCHECK: {len(bad)} table lines not found in the note")
        for ln in bad[:20]:
            print("  MISSING:", ln)


if __name__ == "__main__":
    main()
