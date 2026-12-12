from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import bearing_data as BD
from fmask.strategies import STRATEGIES, make_strategy
from fmask.strategies.adaptive import AdaBNRecalStrategy, FinetuneRecalStrategy

STRATEGIES.setdefault("finetune_recal", FinetuneRecalStrategy)
STRATEGIES.setdefault("adabn_recal", AdaBNRecalStrategy)

CSV = REPO / "results" / "csv"
MET = REPO / "results" / "metrics"
NOTES = REPO / "notes"
BEARINGS = list(BD.BEARINGS)
SEEDS = [0, 1, 2, 3, 4]
DETS = ["ae", "iforest"]
STRATS = {"ae": ["frozen", "finetune", "finetune_recal", "adabn", "adabn_recal", "guard"],
          "iforest": ["frozen", "finetune", "finetune_recal", "guard"]}
ADAPTIVE = {d: [s for s in v if s != "frozen"] for d, v in STRATS.items()}
PROBE_SEED = 2026
PROBE_SLOPES = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TREND_WIN = 21


def real_dir(b):
    return CSV / f"BR_{b}"


def probe_dir(b, s):
    return CSV / f"BRP_{b}" / f"s{s:g}"


def csv_name(det, st, seed):
    return f"core__{det}__{st}__seed{seed}.csv"


def log(msg, root):
    root.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [pid {os.getpid()}] {msg}"
    with open(root / "_progress.log", "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def claim(path: Path) -> bool:
    try:
        fd = os.open(str(path) + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def write_csv(df, path: Path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


@lru_cache(None)
def bearing(b):
    return BD.load_bearing(b)


@lru_cache(None)
def phase_info(b):
    d = bearing(b)
    lab = np.array([c.label for c in d.stream])
    n = len(lab)
    n_ref = int((lab == 0).sum())
    n_slow = int((lab == -1).sum())
    n_final = int((lab == 1).sum())
    assert (lab[:n_ref] == 0).all() and (lab[n_ref:n_ref + n_slow] == -1).all() and (lab[n_ref + n_slow:] == 1).all()
    tk = np.array([c.meta["time_key"] for c in d.stream])
    slow_lo = float(tk[n_ref]) if n_slow else float("nan")
    return dict(n=n, n_ref=n_ref, n_slow=n_slow, n_final=n_final, slow_lo=slow_lo)


def labels_frame(stream):
    return pd.DataFrame({"cycle_id": [c.cycle_id for c in stream], "task_id": [c.task_id for c in stream],
                         "label": [c.label for c in stream], "order": [c.order for c in stream],
                         "time_key": [c.meta.get("time_key", np.nan) for c in stream],
                         "drift_std": [c.meta.get("drift", 0.0) for c in stream]})


def rms_drift(b, cycles):
    from fmask.data.common import fit_scaler
    from fmask.data.voraus import channel_std
    d = bearing(b)
    ch = BD.ramp_channels(b)
    mu = fit_scaler(d.train).mean[ch]
    sd = channel_std(d.train)[ch]
    return np.array([((c.signals[:, ch] - mu) / sd).mean() for c in cycles])


@lru_cache(None)
def real_speeds(b):
    d = bearing(b)
    p = phase_info(b)
    y = rms_drift(b, d.stream)
    t = np.arange(len(y))
    out = dict(bearing=b)
    for ph, a, e in (("slow", p["n_ref"], p["n_ref"] + p["n_slow"]), ("final", p["n_ref"] + p["n_slow"], p["n"])):
        if e - a >= 3:
            out[f"s_{ph}"] = float(np.polyfit(t[a:e], y[a:e], 1)[0])
            out[f"level_end_{ph}"] = float(y[e - 5:e].mean())
        else:
            out[f"s_{ph}"] = float("nan")
            out[f"level_end_{ph}"] = float("nan")
    out["level_ref"] = float(y[:p["n_ref"]].mean()) if p["n_ref"] else float("nan")
    return out


def cmd_speeds(a):
    rows = []
    for b in BEARINGS:
        p = phase_info(b)
        r = real_speeds(b)
        rows.append({**p, **r})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


def factory_for(det, data):
    from fmask.stream import detector_factory
    return detector_factory(det, data)


_FIT_CACHE: dict = {}


def fitted(b, det, seed, data):
    key = (b, det, seed)
    if key not in _FIT_CACHE:
        _FIT_CACHE.clear()
        d = factory_for(det, data)(False)
        d.fit(data.train, seed)
        _FIT_CACHE[key] = d
    return _FIT_CACHE[key]


def make_fitted_strategy(name, b, det, seed, data):
    base = fitted(b, det, seed, data)

    def factory(needs_adapter=False):
        assert not needs_adapter
        c = copy.deepcopy(base)
        c.fit = types.MethodType(lambda self, train, seed=0: self, c)
        return c
    st = make_strategy(name, factory)
    st.fit(data.train, data.calib, seed)
    return st


def run_frame(st, data, det, name, seed):
    scores, alarms = st.run(data.stream)
    return pd.DataFrame({"method": "core", "detector": det, "strategy": name, "seed": seed,
                         "cycle_id": [c.cycle_id for c in data.stream],
                         "task_id": [c.task_id for c in data.stream],
                         "score": np.asarray(scores, float), "alarm": np.asarray(alarms, int)})


def cmd_frozen(a):
    import torch
    torch.set_num_threads(a.threads)
    for b in a.bearings:
        data = bearing(b)
        d = real_dir(b)
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "labels.csv").exists():
            write_csv(labels_frame(data.stream), d / "labels.csv")
        meta_p = d / "_frozen_meta.csv"
        meta = pd.read_csv(meta_p) if meta_p.exists() else pd.DataFrame()
        for det in a.dets:
            for seed in SEEDS:
                out = d / csv_name(det, "frozen", seed)
                if out.exists():
                    continue
                t0 = time.time()
                st = make_fitted_strategy("frozen", b, det, seed, data)
                df = run_frame(st, data, det, "frozen", seed)
                g = make_fitted_strategy("guard", b, det, seed, data)
                row = dict(detector=det, seed=seed, thr0=st.threshold,
                           calib_mean=float(np.mean(st.calib_scores)), guard_mu=g.mu, guard_sd=g.sd,
                           guard_sigma0=g.sigma0, guard_train_task=g.train_task)
                meta = pd.concat([meta, pd.DataFrame([row])], ignore_index=True)
                write_csv(meta, meta_p)
                write_csv(df, out)
                log(f"frozen {b}/{det}/seed{seed}: {time.time() - t0:.0f}s", d)


def probe_data(b, slope):
    from fmask.data.voraus import channel_std, extend_stream, inject_ramp
    data = bearing(b)
    p = phase_info(b)
    pool = [c for c in data.stream if c.label == 0]
    st = extend_stream(pool, p["n"], PROBE_SEED)
    for c in st:
        c.label = 0
    st = inject_ramp(st, BD.ramp_channels(b), slope, p["n_ref"], channel_std(data.train))
    return data.with_stream(st, probe_slope=slope)


def probe_jobs(a):
    return [(b, det, seed, st, s) for b in a.bearings for det in a.dets for seed in SEEDS
            for st in STRATS[det] for s in PROBE_SLOPES]


def cmd_probe(a):
    import torch
    torch.set_num_threads(a.threads)
    cache = {}
    for b, det, seed, name, s in probe_jobs(a):
        d = probe_dir(b, s)
        out = d / csv_name(det, name, seed)
        if out.exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        if not claim(out):
            continue
        try:
            t0 = time.time()
            if (b, s) not in cache:
                cache.clear()
                cache[(b, s)] = probe_data(b, s)
            data = cache[(b, s)]
            if not (d / "labels.csv").exists():
                write_csv(labels_frame(data.stream), d / "labels.csv")
            st = make_fitted_strategy(name, b, det, seed, data)
            write_csv(run_frame(st, data, det, name, seed), out)
            log(f"probe {b}/s{s:g}/{det}/{name}/seed{seed}: {time.time() - t0:.0f}s", CSV / f"BRP_{b}")
        except Exception as e:
            log(f"FAILED probe {b}/s{s:g}/{det}/{name}/seed{seed}: {type(e).__name__}: {e}", CSV / f"BRP_{b}")
        finally:
            Path(str(out) + ".lock").unlink(missing_ok=True)


def cmd_adaptive(a):
    if not a.go:
        print("refusing: phase 3 needs --go (only after the prediction is committed)")
        return
    import torch
    torch.set_num_threads(a.threads)
    for b in a.bearings:
        data = bearing(b)
        d = real_dir(b)
        for det in a.dets:
            for seed in SEEDS:
                for name in ADAPTIVE[det]:
                    out = d / csv_name(det, name, seed)
                    if out.exists() or not claim(out):
                        continue
                    try:
                        t0 = time.time()
                        st = make_fitted_strategy(name, b, det, seed, data)
                        write_csv(run_frame(st, data, det, name, seed), out)
                        log(f"adaptive {b}/{det}/{name}/seed{seed}: {time.time() - t0:.0f}s", d)
                    except Exception as e:
                        log(f"FAILED adaptive {b}/{det}/{name}/seed{seed}: {type(e).__name__}: {e}", d)
                    finally:
                        Path(str(out) + ".lock").unlink(missing_ok=True)


@lru_cache(None)
def mem():
    import masking_boundary as MB
    return MB.memory_settings()


def lag(det, strategy):
    import masking_boundary as MB
    return MB.lag_range(mem()[MB.mem_key(det, strategy)])


def absorbed(D, det, strategy):
    import masking_boundary as MB
    return MB.reference_path(D, mem()[MB.mem_key(det, strategy)])


def phase_masks(b, n=None):
    p = phase_info(b)
    n = n or p["n"]
    o = np.arange(n)
    ref = o < p["n_ref"]
    slow = (o >= p["n_ref"]) & (o < p["n_ref"] + p["n_slow"])
    fin = o >= p["n_ref"] + p["n_slow"]
    return ref, slow, fin


def frozen_meta(b):
    return pd.read_csv(real_dir(b) / "_frozen_meta.csv").drop_duplicates(["detector", "seed"], keep="last")


def frozen_scores(b, det, seed):
    return pd.read_csv(real_dir(b) / csv_name(det, "frozen", seed))


def guard_replay(m, Kb, k, h, mk_window, mk_min, mk_alpha, sigma0):
    import pymannkendall as mkt
    n = len(m)
    alarms = np.zeros(n, int)
    s_j, buf, base, ref = 0.0, [], [], None
    for t in range(n):
        if ref is None:
            base.append(m[t])
            if len(base) >= Kb:
                mb = np.asarray(base)
                ref = (float(mb.mean()), max(float(mb.std(ddof=1)), sigma0))
            continue
        beta, sig = ref
        dd = (m[t] - beta) / sig
        s_j = max(0.0, s_j + dd - k)
        buf.append(dd)
        if len(buf) > mk_window:
            buf.pop(0)
        flag = False
        if len(buf) >= mk_min:
            r = mkt.original_test(np.asarray(buf))
            flag = (r.trend == "increasing") and (r.p < mk_alpha)
        if s_j > h and flag:
            alarms[t] = 1
            s_j = 0.0
            buf.clear()
    return alarms


def guard_defaults():
    import inspect
    from fmask.strategies.guard import GuardStrategy
    p = inspect.signature(GuardStrategy.__init__).parameters
    return {k: p[k].default for k in ("Kb", "k", "h", "mk_window", "mk_min", "mk_alpha")}


def masking_pred(b, score_a, score_f):
    from fmask import metrics as M
    lab = labels_frame(bearing(b).stream)
    p = phase_info(b)
    slow = ("time_key", p["slow_lo"], None) if p["n_slow"] else None
    fa = lab.assign(score=score_a, alarm=0)
    ff = lab.assign(score=score_f, alarm=0)
    r = M.masking_score(fa, ff, None, ref="label0", slow=slow)
    return r["masking_score_slow"], r["masking_score"]


def prediction1():
    rows = []
    gd = guard_defaults()
    for b in BEARINGS:
        p = phase_info(b)
        ref, slow, fin = phase_masks(b)
        meta = frozen_meta(b)
        for det in DETS:
            for seed in SEEDS:
                f = frozen_scores(b, det, seed).score.to_numpy()
                mrow = meta[(meta.detector == det) & (meta.seed == seed)].iloc[0]
                thr0 = float(mrow.thr0)
                fref = float(np.median(f[ref]))
                m = thr0 - fref
                o = np.arange(len(f))
                k_slow = float(np.polyfit(o[slow], f[slow], 1)[0]) if slow.sum() >= 3 else float("nan")
                k_fin = float(np.polyfit(o[fin], f[fin], 1)[0])
                trend = pd.Series(f).rolling(TREND_WIN, center=True, min_periods=1).median().to_numpy()
                D = np.maximum(trend - fref, 0.0)
                fz_al = f > thr0
                base = dict(bearing=b, detector=det, seed=seed, thr0=thr0, ref_median=fref, margin=m,
                            k_slow=k_slow, k_final=k_fin,
                            frozen_alarm_slow=int(fz_al[slow].any()) if slow.any() else np.nan,
                            frozen_alarm_final=int(fz_al[fin].any()),
                            frozen_fa_ref_per1000=1000 * float(fz_al[ref].mean()) if ref.any() else np.nan)
                for st in ADAPTIVE[det]:
                    r = dict(base, strategy=st)
                    if st == "guard":
                        mz = (f - mrow.guard_mu) / mrow.guard_sd
                        al = guard_replay(mz, gd["Kb"], gd["k"], gd["h"], gd["mk_window"], gd["mk_min"],
                                          gd["mk_alpha"], float(mrow.guard_sigma0))
                        r.update(L_max=np.inf, ratio_slow=np.nan, ratio_final=np.nan,
                                 p1a_missed_slow=np.nan, p1a_missed_final=np.nan,
                                 p1_missed_slow=float(not al[slow].any()) if slow.any() else np.nan,
                                 p1_missed_final=float(not al[fin].any()),
                                 p1_masking_slow=np.nan, p1_masking_final=np.nan)
                        rows.append(r)
                        continue
                    L = lag(det, st)[1]
                    R = absorbed(D, det, st)
                    sa = f - R
                    thr = thr0 + (R if st.endswith("_recal") else 0.0)
                    al = sa > thr
                    ms, mf = masking_pred(b, sa, f)
                    rs = k_slow * L / m if m > 0 else np.nan
                    rf = k_fin * L / m if m > 0 else np.nan
                    r.update(L_max=L, ratio_slow=rs, ratio_final=rf,
                             p1a_missed_slow=(float(rs < 1) if m > 0 else 0.0) if slow.any() else np.nan,
                             p1a_missed_final=float(rf < 1) if m > 0 else 0.0,
                             p1_missed_slow=float(not al[slow].any()) if slow.any() else np.nan,
                             p1_missed_final=float(not al[fin].any()),
                             p1_masking_slow=ms, p1_masking_final=mf)
                    rows.append(r)
    return pd.DataFrame(rows)


def probe_outcomes():
    rows = []
    for b in BEARINGS:
        p = phase_info(b)
        ref, slow, fin = phase_masks(b)
        for s in PROBE_SLOPES:
            d = probe_dir(b, s)
            for det in DETS:
                for st in STRATS[det]:
                    for seed in SEEDS:
                        f = d / csv_name(det, st, seed)
                        if not f.exists():
                            continue
                        al = pd.read_csv(f).alarm.to_numpy() > 0
                        rows.append(dict(bearing=b, slope=s, detector=det, strategy=st, seed=seed,
                                         missed_slow=float(not al[slow].any()) if slow.any() else np.nan,
                                         missed_final=float(not al[fin].any()),
                                         fa_ref_per1000=1000 * float(al[ref].mean()) if ref.any() else np.nan))
    return pd.DataFrame(rows)


def probe_boundary(g, col):
    fr = g[g.slope > 0].groupby("slope")[col].mean().sort_index()
    if fr.isna().all():
        return np.nan, "n/a"
    above = (fr >= 0.5).to_numpy()
    sl = fr.index.to_numpy()
    if not above.any():
        return np.nan, "none"
    if above.all():
        return np.nan, "all"
    i = np.flatnonzero(above)[-1]
    if i + 1 >= len(sl):
        j = np.flatnonzero(~above)[-1]
        return float(np.sqrt(sl[j] * sl[j + 1])), "up"
    return float(np.sqrt(sl[i] * sl[i + 1])), "ok"


def probe_frac_at(g, col, s_real):
    fr = g[g.slope > 0].groupby("slope")[col].mean().sort_index()
    if fr.isna().all() or not np.isfinite(s_real) or s_real <= 0:
        return np.nan
    return float(np.interp(np.log(s_real), np.log(fr.index.to_numpy()), fr.to_numpy()))


def prediction2(po):
    rows = []
    for (b, det, st), g in po.groupby(["bearing", "detector", "strategy"]):
        sp = real_speeds(b)
        r = dict(bearing=b, detector=det, strategy=st, n_slopes=g.slope.nunique(), n_runs=len(g))
        for ph in ("slow", "final"):
            sstar, flag = probe_boundary(g, f"missed_{ph}")
            s_real = sp[f"s_{ph}"]
            frac = probe_frac_at(g, f"missed_{ph}", s_real)
            pred = np.nan if not np.isfinite(frac) else float(frac >= 0.5)
            r.update({f"sstar_{ph}": sstar, f"flag_{ph}": flag, f"s_real_{ph}": s_real,
                      f"p2_frac_{ph}": frac, f"p2_missed_{ph}": pred,
                      f"miss0_{ph}": float(g[g.slope == 0][f"missed_{ph}"].mean())})
        rows.append(r)
    return pd.DataFrame(rows)


def f3(x, dp=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{dp}g}" if abs(x) < 1e-2 and x != 0 else f"{x:.{dp}f}"


def table_phases():
    out = ["| bearing | files (life) | train | calib | HI baseline mean / sd (g) | 3σ level (g) | onset t_d (file index) | "
           "stream: ref / slow / final cycles | slow-phase speed s_slow | final-phase speed s_final |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for b in BEARINGS:
        ph = BD.phases(b)
        p = phase_info(b)
        sp = real_speeds(b)
        td = ph["t_d"] if ph["t_d"] is not None else "none"
        out.append(f"| {b} | {ph['n']} | {ph['n_train']} | {ph['n_calib']} | {ph['mu']:.4f} / {ph['sd']:.4f} | "
                   f"{ph['thr']:.4f} | {td} | {p['n_ref']} / {p['n_slow']} / {p['n_final']} | "
                   f"{f3(sp['s_slow'])} | {f3(sp['s_final'])} |")
    return "\n".join(out)


def table_inputs(p1):
    out = ["| bearing | detector | thr0 (median of seeds) | margin m | k slow (score/cycle) | k final | "
           "frozen: seeds alarming in slow / final | frozen FA/1000 ref |", "|---|---|---|---|---|---|---|---|"]
    g0 = p1.drop_duplicates(["bearing", "detector", "seed"])
    for (b, det), g in g0.groupby(["bearing", "detector"], sort=False):
        out.append(f"| {b} | {det} | {f3(g.thr0.median(), 4)} | {f3(g.margin.median(), 4)} | "
                   f"{f3(g.k_slow.median())} | {f3(g.k_final.median())} | "
                   f"{'–' if g.frozen_alarm_slow.isna().all() else int(g.frozen_alarm_slow.sum())}/5 / "
                   f"{int(g.frozen_alarm_final.sum())}/5 | {g.frozen_fa_ref_per1000.median():.0f} |")
    return "\n".join(out)


def _cnt(x):
    x = x.dropna()
    return "–" if len(x) == 0 else f"{int(x.sum())}/{len(x)}"


def table_p1(p1):
    out = ["| bearing | detector | strategy | L_max | k·L/m slow (median) | k·L/m final (median) | "
           "1a ratio rule: missed slow / final | 1 replay: missed slow / final | replay masking slow / final (median) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for (b, det, st), g in p1.groupby(["bearing", "detector", "strategy"], sort=False):
        L = "∞ (anchor = R)" if not np.isfinite(g.L_max.iloc[0]) else f"{g.L_max.iloc[0]:.1f}"
        out.append(f"| {b} | {det} | {st} | {L} | {f3(g.ratio_slow.median())} | {f3(g.ratio_final.median())} | "
                   f"{_cnt(g.p1a_missed_slow)} / {_cnt(g.p1a_missed_final)} | "
                   f"{_cnt(g.p1_missed_slow)} / {_cnt(g.p1_missed_final)} | "
                   f"{f3(g.p1_masking_slow.median(), 2)} / {f3(g.p1_masking_final.median(), 2)} |")
    return "\n".join(out)


def table_probe(po):
    out = []
    for ph in ("slow", "final"):
        out.append(f"\n**Probe missed (of 5) in the {ph} window, by slope**\n")
        sl = PROBE_SLOPES
        out.append("| bearing | detector | strategy | " + " | ".join(f"s={s:g}" for s in sl) + " |")
        out.append("|---" * (len(sl) + 3) + "|")
        for (b, det, st), g in po.groupby(["bearing", "detector", "strategy"], sort=False):
            cells = []
            for s in sl:
                x = g[g.slope == s][f"missed_{ph}"].dropna()
                cells.append("–" if len(x) == 0 else f"{int(x.sum())}")
            out.append(f"| {b} | {det} | {st} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_p2(p2):
    out = ["| bearing | detector | strategy | s*_probe slow | real s_slow | probe missed frac at s_slow | "
           "prediction 2 slow | s*_probe final | real s_final | probe missed frac at s_final | prediction 2 final |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]

    def ss(x, flag):
        return {"none": "no miss on grid", "all": "missed at every slope", "n/a": "–",
                "up": f"misses above {f3(x)}"}.get(flag, f"misses below {f3(x)}")

    def pr(x):
        return "–" if not np.isfinite(x) else ("missed" if x > 0.5 else "detected")
    for _, r in p2.iterrows():
        out.append(f"| {r.bearing} | {r.detector} | {r.strategy} | {ss(r.sstar_slow, r.flag_slow)} | {f3(r.s_real_slow)} | "
                   f"{f3(r.p2_frac_slow, 2)} | {pr(r.p2_missed_slow)} | {ss(r.sstar_final, r.flag_final)} | "
                   f"{f3(r.s_real_final)} | {f3(r.p2_frac_final, 2)} | {pr(r.p2_missed_final)} |")
    return "\n".join(out)


def order_frame(df):
    o = {b: i for i, b in enumerate(BEARINGS)}
    so = {s: i for i, s in enumerate(STRATS["ae"])}
    return df.assign(_b=df.bearing.map(o), _d=df.detector.map({"ae": 0, "iforest": 1}),
                     _s=df.strategy.map(so)).sort_values(["_b", "_d", "_s"]).drop(columns=["_b", "_d", "_s"])


def cmd_predict(a):
    MET.mkdir(parents=True, exist_ok=True)
    p1 = order_frame(prediction1())
    p1.to_csv(MET / "bearing_prediction1_runs.csv", index=False)
    po = probe_outcomes()
    po.to_csv(MET / "bearing_probe_runs.csv", index=False)
    p2 = order_frame(prediction2(po))
    p2.to_csv(MET / "bearing_prediction2.csv", index=False)
    blocks = ["## Phases\n" + table_phases(),
              "## Frozen inputs\n" + table_inputs(p1),
              "## Prediction 1\n" + table_p1(p1),
              "## Probe\n" + table_probe(order_frame(po)),
              "## Prediction 2\n" + table_p2(p2)]
    txt = "\n\n".join(blocks)
    print(txt)
    return txt


def cmd_check(a):
    txt = cmd_predict(a)
    note = (NOTES / "bearing_prediction.md").read_text(encoding="utf-8")
    bad = [ln for ln in txt.splitlines() if ln.startswith("|") and ln not in note]
    print(f"\ncheck: {len(bad)} table lines not found in notes/bearing_prediction.md")
    for ln in bad[:20]:
        print("  ", ln)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("speeds", "frozen", "probe", "predict", "adaptive", "check"):
        p = sp.add_parser(name)
        p.add_argument("--bearings", nargs="+", default=BEARINGS)
        p.add_argument("--dets", nargs="+", default=DETS)
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    {"speeds": cmd_speeds, "frozen": cmd_frozen, "probe": cmd_probe, "predict": cmd_predict,
     "adaptive": cmd_adaptive, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
