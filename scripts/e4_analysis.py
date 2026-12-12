from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from fmask import metrics as M
import score_suppression as SS

WEAR_TEST_START = datetime(2022, 10, 13, 15, 44)
ORIGIN_TIME = WEAR_TEST_START
STEP_ELAPSED_H = 4200.0

PHASES = ["healthy", "leak", "drain_partial", "drain_full", "crash"]
PHASE_SETS = {**{p: [p] for p in PHASES}, "drained": ["drain_partial", "drain_full"]}
PHASE_ORDER = ["healthy", "leak", "drain_partial", "drain_full", "drained", "crash"]
JOINT_OF_TASK = {0: 2, 1: 2, 2: 2, 3: 3, 4: 3, 5: 3}
DEEP_METHOD, DEEP_DET = "core", "ae"
OWA_METHOD = "owa"
COMBO_METHOD, COMBO_DET = "combo", "owa-oneway_or_ae"
N_SEEDS = 5
P1_MIN_SEEDS = 4
P3_MAX_FA = 5.0

SCALAR_COLS = ["detection_delay", "delay_cens", "delay_hours", "delay_hours_cens", "missed",
               "false_alarms_per_1000", "auroc", "n_alarm_leak", "masking_leak", "Dc_leak",
               "rise_adaptive_leak", "rise_frozen_leak"]
PHASE_COLS = [f"alarm_rate_{p}" for p in PHASE_ORDER] + [f"mean_z_{p}" for p in PHASE_ORDER]
METRIC_COLS = SCALAR_COLS + PHASE_COLS
KEY = ["method", "detector", "strategy"]


def load_exp(exp_dir: Path) -> dict:
    labels = M.load_labels(exp_dir / "labels.csv")
    for c in ("phase", "time_key"):
        if c not in labels.columns:
            raise SystemExit(f"error: {exp_dir / 'labels.csv'} lacks column {c}")
    runs = {}
    for f in sorted(exp_dir.glob("*.csv")):
        if f.name == "labels.csv" or f.name.startswith("_"):
            continue
        raw = pd.read_csv(f)
        if raw.empty:
            continue
        r0 = raw.iloc[0]
        runs[(str(r0["method"]), str(r0["detector"]), str(r0["strategy"]), int(r0["seed"]))] = \
            M.join_labels(raw, labels)
    return runs


def task_z(df: pd.DataFrame) -> np.ndarray:
    s = df["score"].to_numpy(float)
    t = df["task_id"].to_numpy()
    lab = df["label"].to_numpy()
    z = np.full(len(df), np.nan)
    for k in np.unique(t):
        m = t == k
        h = m & (lab == 0) & np.isfinite(s)
        if h.sum() < 2:
            continue
        sd = float(s[h].std(ddof=1))
        if not np.isfinite(sd) or sd < M.STD_EPS:
            continue
        z[m] = (s[m] - s[h].mean()) / sd
    return z


def leak_dc(df: pd.DataFrame, frozen) -> float:
    nan = float("nan")
    if frozen is None:
        return nan
    m = df[["cycle_id", "score", "label", "phase"]].merge(
        frozen[["cycle_id", "score"]], on="cycle_id", suffixes=("_a", "_f"))
    ref = (m["label"] == 0).to_numpy()
    ph = (m["phase"] == "leak").to_numpy()
    sa, sf = m["score_a"].to_numpy(float), m["score_f"].to_numpy(float)
    if ph.sum() == 0 or ref.sum() < 2 or not (np.isfinite(sa).all() and np.isfinite(sf).all()):
        return nan
    if float(np.std(sf[ref], ddof=1)) < M.STD_EPS:
        return nan
    zf, za = SS.zpair(sa, sf, ref)
    return float(SS.phase_vals(zf, za, ref, ph)["Dc"])


def analyse_run(df: pd.DataFrame, frozen) -> dict:
    out = {}
    rm = M.run_metrics(df, ref="label0")
    for c in ("onset", "n_cycles", "detection_delay", "missed", "false_alarms_per_1000", "auroc"):
        out[c] = rm[c]
    onset = M.find_onset(df)
    order = df["order"].to_numpy()
    tk = df["time_key"].to_numpy(float)
    alarm = df["alarm"].to_numpy().astype(int) > 0
    after = order >= onset if onset is not None else np.zeros(len(df), bool)
    ph = df["phase"].to_numpy()
    leak = ph == "leak"

    out["delay_hours"] = out["delay_hours_cens"] = out["delay_cens"] = float("nan")
    if onset is not None and after.any():
        t_on = float(tk[after][0])
        hit = alarm & after
        if hit.any():
            out["delay_hours"] = float(tk[hit][0] - t_on)
            out["delay_cens"] = out["detection_delay"]
            out["delay_hours_cens"] = out["delay_hours"]
        else:
            out["delay_cens"] = float(order.max() - onset + 1)
            out["delay_hours_cens"] = float(tk.max() - t_on)
    out["n_alarm_leak"] = int((alarm & leak).sum())

    za, ha = M.standardised_scores(df, onset, "label0")
    zf, hf = M.standardised_scores(frozen, onset, "label0") if frozen is not None else (None, None)
    ids = df.loc[leak, "cycle_id"].to_numpy()
    ra, rf = M.rise(za, ha, ids), M.rise(zf, hf, ids)
    out["rise_adaptive_leak"], out["rise_frozen_leak"] = ra, rf
    out["masking_leak"] = M.masking_from_rises(ra, rf)
    out["Dc_leak"] = leak_dc(df, frozen)

    z = task_z(df)
    for name, members in PHASE_SETS.items():
        m = np.isin(ph, members)
        out[f"alarm_rate_{name}"] = float(alarm[m].mean()) if m.any() else float("nan")
        zz = z[m]
        zz = zz[np.isfinite(zz)]
        out[f"mean_z_{name}"] = float(zz.mean()) if len(zz) else float("nan")
    return out


def _hold(times_by_task: dict, alarm_by_task: dict, tk: np.ndarray, task: np.ndarray) -> np.ndarray:
    res = np.zeros(len(tk), dtype=int)
    for k in np.unique(task):
        if k not in times_by_task:
            continue
        m = task == k
        i = np.searchsorted(times_by_task[k], tk[m], side="right") - 1
        res[m] = np.where(i >= 0, alarm_by_task[k][np.clip(i, 0, None)], 0)
    return res


def combine(df_owa: pd.DataFrame, df_ae: pd.DataFrame) -> pd.DataFrame:
    def prep(d):
        p = d[["time_key", "task_id", "label", "phase", "alarm"]].copy()
        p["tk"] = np.round(p["time_key"].to_numpy(float), 6)
        return p
    a, b = prep(df_owa), prep(df_ae)
    u = pd.concat([a, b], ignore_index=True).drop_duplicates(["tk", "task_id"], keep="first")
    u = u.sort_values(["tk", "task_id"], kind="stable").reset_index(drop=True)
    tk, task = u["tk"].to_numpy(), u["task_id"].to_numpy()
    alarms = []
    for p in (a, b):
        times, al = {}, {}
        for k, g in p.sort_values("tk", kind="stable").groupby("task_id"):
            times[k], al[k] = g["tk"].to_numpy(), (g["alarm"].to_numpy().astype(int) > 0).astype(int)
        alarms.append(_hold(times, al, tk, task))
    return pd.DataFrame({"cycle_id": np.arange(len(u)), "task_id": task, "order": np.arange(len(u)),
                         "label": u["label"].to_numpy(), "phase": u["phase"].to_numpy(),
                         "time_key": u["time_key"].to_numpy(float),
                         "alarm": ((alarms[0] + alarms[1]) > 0).astype(int), "score": np.nan})


def task_leak_rows(df: pd.DataFrame, key: tuple, elapsed_off: float, step_h: float) -> list:
    leak = (df["phase"] == "leak").to_numpy()
    alarm = df["alarm"].to_numpy().astype(int) > 0
    after = (df["time_key"].to_numpy(float) + elapsed_off) >= step_h
    task = df["task_id"].to_numpy()
    rows = []
    for k in sorted(np.unique(task)):
        m = leak & (task == k)
        j = JOINT_OF_TASK.get(int(k), -1)
        n_al = int((alarm & m).sum())
        n_after = int((alarm & m & after).sum())
        rows.append({"method": key[0], "detector": key[1], "strategy": key[2], "seed": key[3],
                     "task_id": int(k), "joint": j, "n_leak_cycles": int(m.sum()),
                     "n_alarm_leak": n_al, "alarm_rate_leak": n_al / m.sum() if m.sum() else float("nan"),
                     "n_alarm_leak_after_step": n_after,
                     "n_alarm_leak_p6": n_al if j == 3 else n_al - n_after})
    return rows


def summarise(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in per_run.groupby(KEY, sort=True):
        r = dict(zip(KEY, k))
        r["n_seeds"] = int(g["seed"].nunique())
        for c in METRIC_COLS:
            r[f"{c}_mean"], r[f"{c}_ci"] = M.mean_ci95(g[c].to_numpy(float))
        rows.append(r)
    return pd.DataFrame(rows)


def _f(x, d=2):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def _mc(mean, ci, d=2):
    if not np.isfinite(mean):
        return "n/a"
    return f"{mean:.{d}f}" if not np.isfinite(ci) else f"{mean:.{d}f} ± {ci:.{d}f}"


def sysname(r) -> str:
    return f"{r['method']}/{r['detector']}/{r['strategy']}"


def _v(per_run, method, detector, strategy, col):
    g = per_run[(per_run.method == method) & (per_run.detector == detector) & (per_run.strategy == strategy)]
    return g.sort_values("seed")[col].to_numpy(float)


def _mean(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def _res(pid, text, status, detail):
    return {"id": pid, "statement": text, "status": status, "numbers": detail}


def _na(pid, text, what):
    return _res(pid, text, "NOT CONFIRMED", f"not evaluable: missing {what}")


def _conf(b):
    return "CONFIRMED" if b else "NOT CONFIRMED"


def predictions(per_run: pd.DataFrame, task_leak: pd.DataFrame) -> list:
    out = []

    def ae(s, c):
        return _v(per_run, DEEP_METHOD, DEEP_DET, s, c)

    def ow(s, c):
        return _v(per_run, OWA_METHOD, "phys", s, c)

    def cm(s, c):
        return _v(per_run, COMBO_METHOD, COMBO_DET, s, c)

    t = "P1 masking: AE finetune and adabn masking score (leak) > 0 in >= 4/5 seeds"
    if len(ae("finetune", "masking_leak")) and len(ae("adabn", "masking_leak")):
        parts, ok = [], True
        for s in ("finetune", "adabn"):
            v = ae(s, "masking_leak")
            npos = int((v > 0).sum())
            ok &= npos >= P1_MIN_SEEDS
            parts.append(f"{s}: {npos}/{len(v)} seeds > 0, scores [" + ", ".join(_f(x, 3) for x in v) + "]")
        out.append(_res("P1", t, _conf(ok), "; ".join(parts)))
    else:
        out.append(_na("P1", t, "AE finetune / adabn runs"))

    t = "P2 alarm-level masking: AE finetune_recal leak alarm rate < AE frozen leak alarm rate (mean over seeds)"
    if len(ae("finetune_recal", "alarm_rate_leak")) and len(ae("frozen", "alarm_rate_leak")):
        a, b = _mean(ae("finetune_recal", "alarm_rate_leak")), _mean(ae("frozen", "alarm_rate_leak"))
        out.append(_res("P2", t, _conf(a < b), f"finetune_recal {_f(a, 3)} vs frozen {_f(b, 3)}"))
    else:
        out.append(_na("P2", t, "AE finetune_recal / frozen runs"))

    t = ("P3 OWA detects: OWA-oneway >= 1 leak alarm in 5/5 seeds, with <= 5 false alarms/1000 healthy "
         "stream cycles (in each seed)")
    if len(ow("oneway", "n_alarm_leak")):
        n_al, fa = ow("oneway", "n_alarm_leak"), ow("oneway", "false_alarms_per_1000")
        ok = len(n_al) == N_SEEDS and bool((n_al >= 1).all()) and bool((fa <= P3_MAX_FA).all())
        out.append(_res("P3", t, _conf(ok), f"{len(n_al)} seeds; leak alarms per seed {[int(x) for x in n_al]}; "
                        f"FA/1000 per seed {[_f(x, 2) for x in fa]}"))
    else:
        out.append(_na("P3", t, "OWA oneway runs"))

    t = "P4 one-way vs symmetric: OWA-oneway leak alarm rate > symmetric's and delay <= symmetric's (means over seeds)"
    if len(ow("oneway", "alarm_rate_leak")) and len(ow("symmetric", "alarm_rate_leak")):
        r1, r2 = _mean(ow("oneway", "alarm_rate_leak")), _mean(ow("symmetric", "alarm_rate_leak"))
        d1, d2 = _mean(ow("oneway", "delay_cens")), _mean(ow("symmetric", "delay_cens"))
        ok = bool(r1 > r2 and d1 <= d2)
        out.append(_res("P4", t, _conf(ok), f"leak alarm rate oneway {_f(r1, 3)} vs symmetric {_f(r2, 3)}; "
                        f"delay (cycles, missed censored) oneway {_f(d1, 1)} vs symmetric {_f(d2, 1)}"))
    else:
        out.append(_na("P4", t, "OWA oneway / symmetric runs"))

    t = ("P5 combined: (OWA-oneway OR AE finetune_recal) delay < AE finetune_recal delay and FA/1000 <= AE "
         "frozen's (means over seeds; delay in hours, missed censored)")
    if len(cm("finetune_recal", "delay_hours_cens")) and len(ae("finetune_recal", "delay_hours_cens")) \
            and len(ae("frozen", "false_alarms_per_1000")):
        dc, da = _mean(cm("finetune_recal", "delay_hours_cens")), _mean(ae("finetune_recal", "delay_hours_cens"))
        fc, ff = _mean(cm("finetune_recal", "false_alarms_per_1000")), _mean(ae("frozen", "false_alarms_per_1000"))
        ok = bool(dc < da and fc <= ff)
        extra = ""
        if len(cm("finetune", "delay_hours_cens")):
            extra = (f"; info (not part of P5), combo with finetune: delay "
                     f"{_f(_mean(cm('finetune', 'delay_hours_cens')), 1)} h, FA/1000 "
                     f"{_f(_mean(cm('finetune', 'false_alarms_per_1000')), 2)}")
        out.append(_res("P5", t, _conf(ok), f"delay combo {_f(dc, 1)} h vs AE finetune_recal {_f(da, 1)} h; "
                        f"FA/1000 combo {_f(fc, 2)} vs AE frozen {_f(ff, 2)}{extra}"))
    else:
        out.append(_na("P5", t, "combined system and/or AE finetune_recal / frozen runs (needs both experiments)"))

    t = ("P6 locality: OWA-oneway leak alarms, joint-3 tasks > joint-2 tasks, excluding joint-2 alarms after the "
         "4200 h step (mean over seeds of the alarm count)")
    g = task_leak[(task_leak.method == OWA_METHOD) & (task_leak.strategy == "oneway")]
    if len(g):
        j3 = g[g.joint == 3].groupby("seed")["n_alarm_leak_p6"].sum()
        j2 = g[g.joint == 2].groupby("seed")["n_alarm_leak_p6"].sum()
        j2all = g[g.joint == 2].groupby("seed")["n_alarm_leak"].sum()
        m3, m2 = float(j3.mean()), float(j2.mean())
        out.append(_res("P6", t, _conf(m3 > m2),
                        f"joint-3 {_f(m3, 1)} vs joint-2 excl. after step {_f(m2, 1)} alarms/seed "
                        f"(joint-2 incl. after step {_f(float(j2all.mean()), 1)}); seeds with J3 > J2: "
                        f"{int((j3 > j2.reindex(j3.index)).sum())}/{len(j3)}"))
    else:
        out.append(_na("P6", t, "OWA oneway runs"))
    return out


def markdown(summary, task_sum, preds, args, elapsed_off, step_tk, n_runs) -> str:
    L = ["# E4 KUKA results tables", "",
         "Generated by `scripts/e4_analysis.py` (not edited by hand). Mean ± 95% t-interval over seeds.",
         f"Runs analysed: {n_runs}. Deep folder `{args.deep}`, OWA folder `{args.owa}`.", ""]
    L += ["## Predictions (protocol P1-P6, evaluated literally)", "",
          "| id | statement | result | numbers |", "|---|---|---|---|"]
    for p in preds:
        L.append(f"| {p['id']} | {p['statement']} | **{p['status']}** | {p['numbers']} |")
    L += ["", "## Detection and masking per system", "",
          "| system | n | delay (cycles) | delay (h) | missed | FA/1000 | AUROC | masking (leak) | Dc (leak) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        def c(col, d=2):
            return _mc(r[f"{col}_mean"], r[f"{col}_ci"], d)
        L.append(f"| {sysname(r)} | {r['n_seeds']} | {c('detection_delay', 1)} | {c('delay_hours', 1)} | "
                 f"{c('missed')} | {c('false_alarms_per_1000')} | {c('auroc', 3)} | {c('masking_leak', 3)} | "
                 f"{c('Dc_leak')} |")
    L += ["", "missed = share of seeds with no alarm at or after onset; delay averaged over seeds that detect.", ""]
    for what, pre, d in (("Alarm rate per phase", "alarm_rate", 3),
                         ("Mean standardised score (z per task vs own healthy stream) per phase", "mean_z", 2)):
        L += [f"## {what}", "", "| system | " + " | ".join(PHASE_ORDER) + " |", "|---|" + "---|" * len(PHASE_ORDER)]
        for _, r in summary.iterrows():
            L.append(f"| {sysname(r)} | " + " | ".join(
                _mc(r[f'{pre}_{p}_mean'], r[f'{pre}_{p}_ci'], d) for p in PHASE_ORDER) + " |")
        L.append("")
    L += ["## OWA leak-phase alarms per task (mean over seeds)", "",
          f"Joint 2 = tasks 0-2, joint 3 = tasks 3-5. 'after step' = elapsed >= {args.step_hours:g} h "
          f"(time_key >= {step_tk:.1f} h; elapsed = time_key + {elapsed_off:.2f} h).", "",
          "| mode | task | joint | leak cycles | alarms | alarm rate | alarms after step |",
          "|---|---|---|---|---|---|---|"]
    for _, r in task_sum.iterrows():
        L.append(f"| {r['strategy']} | {int(r['task_id'])} | {int(r['joint'])} | {r['n_leak_cycles']:.1f} | "
                 f"{r['n_alarm_leak']:.2f} | {r['alarm_rate_leak']:.3f} | {r['n_alarm_leak_after_step']:.2f} |")
    L += ["", "## Choices", "",
          "- Delay, missed, FA/1000, AUROC: `fmask.metrics.run_metrics` (ref label0; onset = first label-1 cycle = first leak cycle; an alarm in any later phase counts).",
          "- Masking (leak): `1 - rise_adaptive/rise_frozen` over leak-phase cycles only, z pooled over the healthy stream (label 0) as in compute_metrics; frozen = the `frozen` run of the same method/detector/seed. Dc (leak): `score_suppression.zpair/phase_vals` (medians, frozen reference).",
          "- Per-phase mean z is per task; masking and Dc use the pooled reference (as defined elsewhere).",
          "- Combined systems: union of (time_key, task_id) cycles, per-task zero-order hold of each system's latest alarm, OR; no score, so AUROC/masking/Dc n/a. Delay in cycles is on the union axis and not comparable with deep systems; P5 uses delay in hours.",
          "- Missed runs get censored delay = end of stream - onset (lower bound) in P4/P5.",
          "- P1/P3: literal seed counts (4 or 5 of 5; fewer than 5 seeds present cannot confirm P3). The P3 FA bound applies in each seed. P2, P4, P5, P6 compare means over seeds.",
          f"- Time origin assumption: earliest fingerprint = {args.origin_time} (wear test start {WEAR_TEST_START.strftime('%Y-%m-%d %H:%M')}); check against the earliest file name when the download is complete."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results", help="results root (relative paths resolve against the repo root)")
    ap.add_argument("--deep", default="E4_kuka")
    ap.add_argument("--owa", default="E4_kuka_owa")
    ap.add_argument("--tag", default="E4", help="prefix of the metrics files")
    ap.add_argument("--notes-out", default="notes/kuka_results_tables.md")
    ap.add_argument("--origin-time", default=ORIGIN_TIME.strftime("%Y-%m-%d %H:%M"),
                    help="datetime of time_key = 0 (earliest fingerprint)")
    ap.add_argument("--step-hours", type=float, default=STEP_ELAPSED_H)
    a = ap.parse_args(argv)

    root = Path(a.root)
    if not root.is_absolute():
        root = REPO / root
    notes_out = Path(a.notes_out)
    if not notes_out.is_absolute():
        notes_out = REPO / notes_out
    origin = datetime.strptime(a.origin_time, "%Y-%m-%d %H:%M")
    elapsed_off = (origin - WEAR_TEST_START).total_seconds() / 3600.0
    step_tk = a.step_hours - elapsed_off

    deep, owa = {}, {}
    if (root / "csv" / a.deep / "labels.csv").exists():
        deep = load_exp(root / "csv" / a.deep)
    if (root / "csv" / a.owa / "labels.csv").exists():
        owa = load_exp(root / "csv" / a.owa)
    if not deep and not owa:
        print(f"error: no runs under {root / 'csv' / a.deep} or {root / 'csv' / a.owa}", file=sys.stderr)
        return 1

    rows, task_rows = [], []
    for runs in (deep, owa):
        by_seed = {(m, d, sd, st): df for (m, d, st, sd), df in runs.items()}
        for (method, det, strat, seed), df in sorted(runs.items()):
            fz, tag = M._find_frozen(by_seed, method, det, seed)
            r = {"method": method, "detector": det, "strategy": strat, "seed": seed, "frozen_ref": tag}
            r.update(analyse_run(df, fz))
            rows.append(r)
            if method == OWA_METHOD:
                task_rows += task_leak_rows(df, (method, det, strat, seed), elapsed_off, a.step_hours)

    for strat in ("finetune_recal", "finetune"):
        for seed in sorted({k[3] for k in owa}):
            ko, kd = (OWA_METHOD, "phys", "oneway", seed), (DEEP_METHOD, DEEP_DET, strat, seed)
            if ko in owa and kd in deep:
                r = {"method": COMBO_METHOD, "detector": COMBO_DET, "strategy": strat, "seed": seed,
                     "frozen_ref": ""}
                r.update(analyse_run(combine(owa[ko], deep[kd]), None))
                rows.append(r)

    per_run = pd.DataFrame(rows).sort_values(KEY + ["seed"]).reset_index(drop=True)
    summary = summarise(per_run)
    tcols = ["method", "detector", "strategy", "seed", "task_id", "joint", "n_leak_cycles", "n_alarm_leak",
             "alarm_rate_leak", "n_alarm_leak_after_step", "n_alarm_leak_p6"]
    task_leak = pd.DataFrame(task_rows, columns=tcols)
    if len(task_leak):
        task_sum = task_leak.groupby(["strategy", "task_id", "joint"], as_index=False)[tcols[6:]].mean()
    else:
        task_sum = pd.DataFrame(columns=["strategy", "task_id", "joint"] + tcols[6:])
    preds = predictions(per_run, task_leak)

    out = root / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out / f"{a.tag}_per_run.csv", index=False)
    summary.to_csv(out / f"{a.tag}_summary.csv", index=False)
    task_leak.to_csv(out / f"{a.tag}_task_leak.csv", index=False)
    task_sum.to_csv(out / f"{a.tag}_task_summary.csv", index=False)
    pd.DataFrame(preds).to_csv(out / f"{a.tag}_predictions.csv", index=False)
    notes_out.parent.mkdir(parents=True, exist_ok=True)
    notes_out.write_text(markdown(summary, task_sum, preds, a, elapsed_off, step_tk, len(per_run)),
                         encoding="utf-8")

    print(f"{a.tag}: {len(per_run)} runs, {len(summary)} systems -> {out}; tables -> {notes_out}")
    for p in preds:
        print(f"{p['id']}: {p['status']}  {p['numbers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
