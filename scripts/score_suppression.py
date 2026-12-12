from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.metrics import join_labels, load_labels

CSV = REPO / "results" / "csv"
OUT = REPO / "results" / "metrics"
FIG = REPO / "paper" / "figures"

INCLUDED = {"finetune", "finetune_recal", "adabn", "adabn_recal", "taad",
            "m2n2", "m2n2_notrend", "m2n2_static"}
IDENTITY = {"conformal", "conformal_adaptive"}
FAMILY = {"finetune": "finetune*", "finetune_recal": "finetune*", "adabn": "adabn*",
          "adabn_recal": "adabn*", "m2n2": "TTA (M2N2)", "m2n2_notrend": "TTA (M2N2)",
          "m2n2_static": "TTA (M2N2)", "taad": "other"}
N_BOOT = 10_000
PHASES = ["slow", "final"]
CTRL = ["ctrl_healthy", "ctrl_condshift"]


def settings():
    out = []
    for f in ["E1f1_mid", "E1f1_mvtflow", "E1f1_m2n2"]:
        out.append(("ME-AD", f, CSV / f, "mead", np.nan))
    for exp, folder in [("E2", "E2_ramp"), ("E2L", "E2L_ramp"), ("E2B", "E2B_boundary"),
                        ("E2BS", "E2BS_boundary")]:
        for cond in ("notask", "tasks"):
            for d in sorted((CSV / folder).glob(f"{cond}_s*")):
                s = float(d.name.split("_s")[1])
                ds = "voraus" if cond == "notask" else "voraus-tasks"
                out.append((ds, f"{exp}/{d.name}", d, "voraus", s))
    for b in ["BR_S1B3", "BR_S1B4", "BR_S2B1", "BR_S3B3"]:
        out.append(("bearings", b, CSV / b, "bearing", np.nan))
    out.append(("NIST", "E3_nist", CSV / "E3_nist", "nist", np.nan))
    return out


def load_runs(folder: Path):
    labels = load_labels(folder / "labels.csv")
    runs = {}
    for f in sorted(folder.glob("*.csv")):
        if f.name == "labels.csv" or f.name.startswith("_"):
            continue
        raw = pd.read_csv(f)
        if raw.empty:
            continue
        r0 = raw.iloc[0]
        runs[(str(r0.method), str(r0.detector), str(r0.strategy), int(r0.seed))] = join_labels(raw, labels)
    return runs


def masks(df: pd.DataFrame, kind: str) -> dict:
    lab = df["label"].to_numpy()
    n = len(df)
    m = {}
    if kind in ("mead", "bearing", "voraus"):
        m["ref"] = lab == 0
    if kind == "mead":
        tk = df["time_key"].to_numpy(float)
        m["slow"] = (tk >= 0.80) & (tk < 1.01) & (lab != 1)
        m["final"] = lab == 1
    elif kind == "bearing":
        m["slow"] = lab == -1
        m["final"] = lab == 1
    elif kind == "voraus":
        idx = np.flatnonzero(lab == 1)
        h = len(idx) // 2
        m["slow"] = np.isin(np.arange(n), idx[:h])
        m["final"] = np.isin(np.arange(n), idx[h:])
    elif kind == "nist":
        seg = df["segment"].to_numpy()
        m["ref"] = seg == 0
        m["condshift"] = seg >= 1
    ridx = np.flatnonzero(m["ref"])
    h = len(ridx) // 2
    m["R1"] = np.isin(np.arange(n), ridx[:h])
    m["R2"] = np.isin(np.arange(n), ridx[h:])
    return m


def zpair(sa, sf, ref):
    mu, sd = float(np.mean(sf[ref])), float(np.std(sf[ref], ddof=1))
    return (sf - mu) / sd, (sa - mu) / sd


def phase_vals(zf, za, ref, ph):
    d = float(np.median(zf[ph]) - np.median(za[ph]))
    rf = float(np.median(zf[ph]) - np.median(zf[ref]))
    ra = float(np.median(za[ph]) - np.median(za[ref]))
    s = 1.0 - ra / rf if rf > 1.0 else np.nan
    return dict(D=d, Dc=rf - ra, rise_F=rf, rise_A=ra, S=s,
                medzF=float(np.median(zf[ph])), medzA=float(np.median(za[ph])), n_cyc=int(ph.sum()))


def run_rows(sa, sf, m):
    rows = {}
    if "slow" in m:
        zf, za = zpair(sa, sf, m["ref"])
        for ph in PHASES:
            if m[ph].sum() > 0:
                rows[ph] = phase_vals(zf, za, m["ref"], m[ph])
    zf, za = zpair(sa, sf, m["R1"])
    rows["ctrl_healthy"] = phase_vals(zf, za, m["R1"], m["R2"])
    if "condshift" in m:
        zf, za = zpair(sa, sf, m["ref"])
        rows["ctrl_condshift"] = phase_vals(zf, za, m["ref"], m["condshift"])
    return rows


def compute_runs():
    rows, ident = [], []
    for ds, setting, folder, kind, slope in settings():
        runs = load_runs(folder)
        for (meth, det, st, seed), df in runs.items():
            if st not in INCLUDED | IDENTITY:
                continue
            fz = runs.get((meth, det, "frozen", seed))
            if fz is None:
                raise RuntimeError(f"no frozen pair for {setting} {meth} {det} {st} {seed}")
            j = df[["cycle_id", "score"]].merge(fz[["cycle_id", "score"]], on="cycle_id",
                                                suffixes=("_a", "_f"), how="inner")
            assert len(j) == len(df) == len(fz) and (j["cycle_id"].to_numpy() == df["cycle_id"].to_numpy()).all()
            sa, sf = j["score_a"].to_numpy(float), j["score_f"].to_numpy(float)
            assert np.isfinite(sa).all() and np.isfinite(sf).all()
            if st in IDENTITY:
                ident.append(dict(dataset=ds, setting=setting, detector=det, strategy=st, seed=seed,
                                  max_abs_diff=float(np.max(np.abs(sa - sf)))))
                continue
            base = st.replace("_recal", "")
            if base != st and (meth, det, base, seed) in runs:
                b = runs[(meth, det, base, seed)]
                ident.append(dict(dataset=ds, setting=setting, detector=det, strategy=f"{st} vs {base}",
                                  seed=seed, max_abs_diff=float(np.max(np.abs(
                                      df["score"].to_numpy(float) - b["score"].to_numpy(float))))))
            m = masks(df, kind)
            for ph, v in run_rows(sa, sf, m).items():
                rows.append(dict(dataset=ds, setting=setting, slope=slope, method=meth, detector=det,
                                 strategy=st, family=FAMILY[st], seed=seed, phase=ph, **v))
    return pd.DataFrame(rows), pd.DataFrame(ident)


def boot_ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    b = np.median(x[rng.integers(0, len(x), size=(N_BOOT, len(x)))], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def pool_groups(runs: pd.DataFrame):
    rng = np.random.default_rng(0)
    rows = []
    keys = ["dataset", "setting", "slope", "method", "detector", "strategy", "family", "phase"]
    for k, g in runs.groupby(keys, sort=True, dropna=False):
        r = dict(zip(keys, k))
        r["n_seeds"] = len(g)
        for v in ("D", "Dc"):
            r[v] = float(np.median(g[v]))
            r[f"{v}_lo"], r[f"{v}_hi"] = boot_ci(g[v], rng)
        s = g["S"].to_numpy(float)
        r["S_n"] = int(np.isfinite(s).sum())
        r["S"] = float(np.nanmedian(s)) if r["S_n"] else np.nan
        r["rise_F"] = float(np.median(g["rise_F"]))
        rows.append(r)
    return pd.DataFrame(rows)


def balanced_voraus(runs: pd.DataFrame):
    rng = np.random.default_rng(0)
    v = runs[runs.dataset == "voraus"].copy()
    v["exp"] = v["setting"].str.split("/").str[0]
    rows = []
    for (exp, det, st, ph), g in v.groupby(["exp", "detector", "strategy", "phase"], sort=True):
        p = {val: g.pivot_table(index="seed", columns="slope", values=val) for val in ("D", "Dc")}
        r = dict(dataset="voraus", setting=exp, detector=det, strategy=st, family=FAMILY[st], phase=ph,
                 n_slopes=p["D"].shape[1])
        for val, P in p.items():
            A = P.to_numpy()
            r[val] = float(np.median(np.median(A, axis=0)))
            bi = rng.integers(0, A.shape[0], size=(N_BOOT, A.shape[0]))
            b = np.median(np.median(A[bi], axis=1), axis=1)
            r[f"{val}_lo"], r[f"{val}_hi"] = float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
        rows.append(r)
    return pd.DataFrame(rows)


def wil(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0, median=np.nan, frac_pos=np.nan, p_wilcoxon=np.nan)
    p = float(stats.wilcoxon(x, alternative="greater").pvalue) if np.any(x != 0) else np.nan
    return dict(n=len(x), median=float(np.median(x)), frac_pos=float(np.mean(x > 0)), p_wilcoxon=p)


def tests(groups: pd.DataFrame, bal: pd.DataFrame):
    rows = []
    main = groups[groups.dataset.isin(["ME-AD", "voraus", "bearings"])]
    nonv = main[main.dataset != "voraus"]
    balanced = pd.concat([nonv, bal], ignore_index=True)
    for ph in PHASES:
        for val in ("D", "Dc"):
            rows.append(dict(test="main: all groups", phase=ph, value=val, **wil(main[main.phase == ph][val])))
            rows.append(dict(test="balance: voraus collapsed over slopes", phase=ph, value=val,
                             **wil(balanced[balanced.phase == ph][val])))
            nore = main[~main.strategy.str.endswith("_recal")]
            rows.append(dict(test="sensitivity: *_recal dropped (same scores)", phase=ph, value=val,
                             **wil(nore[nore.phase == ph][val])))
            for ds in ["ME-AD", "voraus", "bearings"]:
                rows.append(dict(test=f"dataset: {ds}", phase=ph, value=val,
                                 **wil(main[(main.phase == ph) & (main.dataset == ds)][val])))
            rows.append(dict(test="secondary: voraus-tasks", phase=ph, value=val,
                             **wil(groups[(groups.dataset == "voraus-tasks") & (groups.phase == ph)][val])))
    k = ["dataset", "setting", "detector", "strategy"]
    ctrl = groups[groups.phase == "ctrl_healthy"].set_index(k)["Dc"]
    for ph in PHASES:
        g = main[main.phase == ph].set_index(k)
        diff = g["Dc"] - ctrl.reindex(g.index)
        for ds in ["ME-AD", "voraus", "bearings"]:
            rows.append(dict(test=f"post-hoc: Dc minus ctrl Dc, {ds}", phase=ph, value="Dc-Dc_ctrl",
                             **wil(diff[diff.index.get_level_values(0) == ds])))
    for ph in CTRL:
        for val in ("D", "Dc"):
            for ds in ["ME-AD", "voraus", "bearings", "NIST"]:
                g = groups[(groups.dataset == ds) & (groups.phase == ph)]
                if len(g):
                    r = wil(g[val])
                    r["p_two_sided"] = float(stats.wilcoxon(g[val]).pvalue) if np.any(g[val] != 0) else np.nan
                    r["median_abs"] = float(np.median(np.abs(g[val])))
                    rows.append(dict(test=f"control: {ds}", phase=ph, value=val, **r))
    return pd.DataFrame(rows)


def family_table(groups: pd.DataFrame):
    rows = []
    g = groups[groups.dataset.isin(["ME-AD", "voraus", "bearings"])]
    for (ds, fam, ph), h in g.groupby(["dataset", "family", "phase"], sort=True):
        rows.append(dict(dataset=ds, family=fam, phase=ph, n=len(h), median_D=float(np.median(h.D)),
                         frac_D_pos=float(np.mean(h.D > 0)), median_Dc=float(np.median(h.Dc)),
                         median_S=float(np.nanmedian(h.S)) if h.S.notna().any() else np.nan,
                         n_S=int(h.S.notna().sum())))
    return pd.DataFrame(rows)


def slope_table(groups: pd.DataFrame):
    v = groups[(groups.dataset == "voraus") & groups.phase.isin(PHASES)].copy()
    v["exp"] = v["setting"].str.split("/").str[0]
    rows = []
    for (exp, det, st, ph), g in v.groupby(["exp", "detector", "strategy", "phase"], sort=True):
        g = g.sort_values("slope")
        r = dict(exp=exp, detector=det, strategy=st, phase=ph, n_slopes=len(g))
        for val in ("D", "S"):
            ok = g[val].notna()
            r[f"n_{val}"] = int(ok.sum())
            r[f"rho_{val}"] = (float(stats.spearmanr(g.slope[ok], g[val][ok]).statistic)
                               if ok.sum() >= 3 and g[val][ok].nunique() > 1 else np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def figure(groups: pd.DataFrame, bal: pd.DataFrame, path_base: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rows_for(ds):
        if ds == "voraus":
            g = bal.copy()
            ctrl = groups[(groups.dataset == "voraus") & (groups.phase == "ctrl_healthy")].copy()
            ctrl["exp"] = ctrl.setting.str.split("/").str[0]
            c = ctrl.groupby(["exp", "detector", "strategy"]).D.median().reset_index()
            c = c.rename(columns={"exp": "setting"})
            labs = g[g.phase == "slow"][["setting", "detector", "strategy"]].drop_duplicates()
            return g, c, labs
        g = groups[groups.dataset == ds]
        c = g[g.phase == "ctrl_healthy"][["setting", "detector", "strategy", "D", "D_lo", "D_hi"]]
        labs = g[g.phase == ("slow" if ds != "NIST" else "ctrl_healthy")][
            ["setting", "detector", "strategy"]].drop_duplicates()
        return g, c, labs

    dsets = ["ME-AD", "bearings", "voraus", "NIST"]
    nrows = {ds: len(rows_for(ds)[2]) for ds in dsets}
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.22 * max(nrows.values()) + 1.8),
                             gridspec_kw=dict(wspace=0.9))
    col = {"slow": "#1f6fb4", "final": "#d9822b"}
    for ax, ds in zip(axes, dsets):
        g, c, labs = rows_for(ds)
        labs = labs.sort_values(["setting", "detector", "strategy"]).reset_index(drop=True)
        ylab = []
        for i, r in labs.iterrows():
            y = -i
            sel = (g.setting == r.setting) & (g.detector == r.detector) & (g.strategy == r.strategy)
            short = r.setting.replace("E1f1_", "").replace("BR_", "")
            ylab.append(f"{short} {r.detector} {r.strategy}")
            if ds == "NIST":
                for ph, off, cc in (("ctrl_healthy", 0.15, "0.55"), ("ctrl_condshift", -0.15, "0.80")):
                    h = g[sel & (g.phase == ph)].iloc[0]
                    ax.errorbar(h.D, y + off, xerr=[[h.D - h.D_lo], [h.D_hi - h.D]], fmt="s", color=cc,
                                ms=3, lw=1, label=("healthy split" if ph == "ctrl_healthy" else
                                                   "condition change") if i == 0 else None)
                continue
            for ph, off in (("slow", 0.2, ), ("final", -0.2)):
                h = g[sel & (g.phase == ph)]
                if len(h):
                    h = h.iloc[0]
                    ax.errorbar(h.D, y + off, xerr=[[h.D - h.D_lo], [h.D_hi - h.D]], fmt="o",
                                color=col[ph], ms=3, lw=1, label=ph if i == 0 else None)
            cs = c[(c.setting == r.setting) & (c.detector == r.detector) & (c.strategy == r.strategy)]
            if len(cs):
                cr = cs.iloc[0]
                if ds == "voraus":
                    ax.plot(cr.D, y, "s", color="0.6", ms=3, label="healthy control" if i == 0 else None)
                else:
                    ax.errorbar(cr.D, y, xerr=[[cr.D - cr.D_lo], [cr.D_hi - cr.D]], fmt="s", color="0.6",
                                ms=3, lw=1, label="healthy control" if i == 0 else None)
        xs = np.concatenate([g[[k for k in ("D", "D_lo", "D_hi") if k in g]].to_numpy(float).ravel(),
                             c[[k for k in ("D", "D_lo", "D_hi") if k in c]].to_numpy(float).ravel()])
        xs = xs[np.isfinite(xs)]
        ax.set_xlim(min(-1.5, xs.min() * 1.6), max(3.0, xs.max() * 2.5))
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(-np.arange(len(labs)))
        ax.set_yticklabels(ylab, fontsize=6)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("D = median z frozen - median z adaptive", fontsize=7)
        title = {"voraus": "voraus ramps (median over slopes)", "NIST": "NIST (healthy only, control)"}.get(ds, ds)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False)
        ax.set_ylim(-max(nrows.values()) + 0.3, 0.7)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_base}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fmt(x, d=2):
    return "nan" if not np.isfinite(x) else f"{x:.{d}f}"


def main():
    runs, ident = compute_runs()
    groups = pool_groups(runs)
    bal = balanced_voraus(runs)
    t = tests(groups, bal)
    fam = family_table(groups)
    sl = slope_table(groups)
    OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUT / "score_suppression_runs.csv", index=False)
    groups.to_csv(OUT / "score_suppression_groups.csv", index=False)
    bal.to_csv(OUT / "score_suppression_voraus_balanced.csv", index=False)
    t.to_csv(OUT / "score_suppression_tests.csv", index=False)
    fam.to_csv(OUT / "score_suppression_family.csv", index=False)
    sl.to_csv(OUT / "score_suppression_slope.csv", index=False)
    ident.to_csv(OUT / "score_suppression_identity.csv", index=False)
    figure(groups, bal, FIG / "fig_score_suppression")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(f"runs {len(runs)} rows, {runs.groupby(['setting','detector','strategy','seed']).ngroups} adaptive runs; "
          f"groups {len(groups)}")
    conf = ident[ident.strategy.isin(IDENTITY)]
    rec = ident[~ident.strategy.isin(IDENTITY)]
    print(f"identity check conformal*: {len(conf)} runs, max |score - frozen| = {conf.max_abs_diff.max():.3g}")
    print(f"identity check *_recal vs base: {len(rec)} run pairs, max |score diff| = {rec.max_abs_diff.max():.3g}")
    print("\n== TESTS")
    print(t.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n== FAMILY")
    print(fam.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n== GROUPS ME-AD / bearings (D [CI], Dc, S)")
    g = groups[groups.dataset.isin(["ME-AD", "bearings", "NIST"])]
    for _, r in g.iterrows():
        print(f"{r.dataset:8s} {r.setting:12s} {r.detector:8s} {r.strategy:14s} {r.phase:14s} "
              f"D {fmt(r.D)} [{fmt(r.D_lo)}, {fmt(r.D_hi)}]  Dc {fmt(r.Dc)}  S {fmt(r.S)} (n={r.S_n})  riseF {fmt(r.rise_F)}")
    print("\n== VORAUS balanced (median over slopes)")
    print(bal.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n== VORAUS slope relation")
    print(sl.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    for ph in PHASES:
        s = sl[sl.phase == ph]
        print(f"slope {ph}: rho_D median {fmt(s.rho_D.median())}, positive {int((s.rho_D > 0).sum())}/{int(s.rho_D.notna().sum())}; "
              f"rho_S median {fmt(s.rho_S.median())}, negative {int((s.rho_S < 0).sum())}/{int(s.rho_S.notna().sum())}")
    v = groups[groups.dataset == "voraus"]
    print("\n== VORAUS S availability: groups with finite S per phase:",
          {ph: f"{int(v[v.phase == ph].S.notna().sum())}/{int((v.phase == ph).sum())}" for ph in PHASES})


if __name__ == "__main__":
    main()
