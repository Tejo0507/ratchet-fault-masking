from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

NAN = float("nan")
KEYS = ["method", "detector", "strategy"]
RISE_EPS = 1e-6
STD_EPS = 1e-12
METRICS = [
    "detection_delay",
    "missed",
    "false_alarms_per_1000",
    "false_alarms_per_1000_pre",
    "auroc",
    "auprc",
    "masking_score",
    "false_alarms_per_1000_ref",
    "masking_score_slow",
    "alarm_rate_slow",
]


def load_labels(path) -> pd.DataFrame:
    return pd.read_csv(path)


def join_labels(run: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.drop(columns=[c for c in ("task_id",) if c in labels.columns])
    df = run.drop(columns=[c for c in lab.columns if c in run.columns and c != "cycle_id"]).merge(
        lab, on="cycle_id", how="inner"
    )
    return df.sort_values("order", kind="stable").reset_index(drop=True)


def find_onset(df: pd.DataFrame, onset=None):
    if onset is not None:
        return int(onset)
    o = df.loc[df["label"] == 1, "order"]
    return int(o.min()) if len(o) else None


def _safe_div(a, b):
    return 1000.0 * a / b if b > 0 else NAN


def _range_mask(df: pd.DataFrame, rng) -> np.ndarray:
    col, lo, hi = rng
    v = df[col].to_numpy(dtype=float)
    m = np.ones(len(df), bool)
    if lo is not None:
        m &= v >= lo
    if hi is not None:
        m &= v < hi
    return m


def reference_mask(df: pd.DataFrame, onset, ref="label0") -> np.ndarray:
    if ref is None or ref == "label0":
        return (df["label"] == 0).to_numpy()
    if ref == "pre":
        if onset is None:
            return np.zeros(len(df), bool)
        return ((df["label"] == 0) & (df["order"] < onset)).to_numpy()
    return _range_mask(df, ref)


def slow_mask(df: pd.DataFrame, slow) -> np.ndarray:
    if slow is None:
        return np.zeros(len(df), bool)
    return _range_mask(df, slow) & (df["label"] != 1).to_numpy()


def run_metrics(df: pd.DataFrame, onset=None, ref="label0", slow=None) -> dict:
    onset = find_onset(df, onset)
    order = df["order"].to_numpy()
    label = df["label"].to_numpy()
    alarm = df["alarm"].to_numpy().astype(int) > 0
    score = df["score"].to_numpy(dtype=float)

    out = {"onset": NAN if onset is None else onset, "n_cycles": len(df),
           "n_faulty": int(((label == 1) & (order >= (onset if onset is not None else np.inf))).sum())}

    delay, missed = NAN, NAN
    if onset is not None and (order >= onset).any():
        hits = alarm & (order >= onset)
        if hits.any():
            delay, missed = float(order[hits].min() - onset), 0.0
        else:
            missed = 1.0
    out["detection_delay"] = delay
    out["missed"] = missed

    pre = (order < onset) if onset is not None else np.ones(len(df), bool)
    l0 = label == 0
    out["false_alarms_per_1000"] = _safe_div(int((alarm & l0).sum()), int(l0.sum()))
    out["false_alarms_per_1000_pre"] = _safe_div(int((alarm & l0 & pre).sum()), int((l0 & pre).sum()))
    rm = reference_mask(df, onset, ref)
    out["false_alarms_per_1000_ref"] = _safe_div(int((alarm & rm).sum()), int(rm.sum()))
    sm = slow_mask(df, slow)
    out["alarm_rate_slow"] = float(alarm[sm].mean()) if sm.any() else NAN

    ok = np.isfinite(score) & (label >= 0)
    if len(np.unique(label[ok])) == 2:
        out["auroc"] = float(roc_auc_score(label[ok], score[ok]))
        out["auprc"] = float(average_precision_score(label[ok], score[ok]))
    else:
        out["auroc"] = out["auprc"] = NAN
    return out


def standardised_scores(df: pd.DataFrame, onset, ref="label0"):
    if onset is None:
        return None, None
    s = df.set_index("cycle_id")["score"].astype(float)
    hid = df.loc[reference_mask(df, onset, ref), "cycle_id"]
    h = s.loc[hid]
    h = h[np.isfinite(h)]
    if len(h) < 2:
        return None, None
    sd = float(h.std(ddof=1))
    if not np.isfinite(sd) or sd < STD_EPS:
        return None, None
    return (s - float(h.mean())) / sd, h.index


def faulty_ids(df: pd.DataFrame, onset) -> np.ndarray:
    if onset is None:
        return np.array([], dtype=df["cycle_id"].dtype)
    m = (df["label"] == 1) & (df["order"] >= onset)
    return df.loc[m, "cycle_id"].to_numpy()


def rise(z: pd.Series, healthy_ids, ids) -> float:
    if z is None or len(ids) == 0:
        return NAN
    return float(np.nanmean(z.reindex(ids).to_numpy()) - np.nanmean(z.loc[healthy_ids].to_numpy()))


def masking_from_rises(rise_adaptive: float, rise_frozen: float) -> float:
    if not (np.isfinite(rise_adaptive) and np.isfinite(rise_frozen)) or abs(rise_frozen) < RISE_EPS:
        return NAN
    return 1.0 - rise_adaptive / rise_frozen


def masking_score(df_adapt, df_frozen, onset=None, ref="label0", slow=None) -> dict:
    onset = find_onset(df_adapt, onset)
    za, ha = standardised_scores(df_adapt, onset, ref)
    zf, hf = standardised_scores(df_frozen, onset, ref) if df_frozen is not None else (None, None)
    ids = faulty_ids(df_adapt, onset)
    ra, rf = rise(za, ha, ids), rise(zf, hf, ids)
    out = {"rise_adaptive": ra, "rise_frozen": rf, "masking_score": masking_from_rises(ra, rf)}
    sids = df_adapt.loc[slow_mask(df_adapt, slow), "cycle_id"].to_numpy()
    rsa, rsf = rise(za, ha, sids), rise(zf, hf, sids)
    out.update({"rise_slow_adaptive": rsa, "rise_slow_frozen": rsf,
                "masking_score_slow": masking_from_rises(rsa, rsf)})
    return out


def masking_blocks(df_adapt, df_frozen, onset=None, n_blocks: int = 10, ref="label0") -> pd.DataFrame:
    cols = ["block", "block_start_order", "block_end_order", "n_cycles",
            "rise_adaptive", "rise_frozen", "masking_score"]
    onset = find_onset(df_adapt, onset)
    za, ha = standardised_scores(df_adapt, onset, ref)
    zf, hf = standardised_scores(df_frozen, onset, ref) if df_frozen is not None else (None, None)
    ids = faulty_ids(df_adapt, onset)
    if za is None or len(ids) == 0:
        return pd.DataFrame(columns=cols)
    ord_of = df_adapt.set_index("cycle_id")["order"]
    rows = []
    for b, blk in enumerate(np.array_split(ids, n_blocks)):
        if len(blk) == 0:
            continue
        ra, rf = rise(za, ha, blk), rise(zf, hf, blk)
        rows.append({"block": b, "block_start_order": int(ord_of.loc[blk[0]]),
                     "block_end_order": int(ord_of.loc[blk[-1]]), "n_cycles": len(blk),
                     "rise_adaptive": ra, "rise_frozen": rf,
                     "masking_score": masking_from_rises(ra, rf)})
    return pd.DataFrame(rows, columns=cols)


def _find_frozen(runs: dict, method, detector, seed):
    for m, tag in ((method, "same_method"), ("core", "core")):
        k = (m, detector, seed, "frozen")
        if k in runs:
            return runs[k], tag
    return None, ""


def compute_experiment(exp_dir, onset=None, n_blocks: int = 10, ref="label0", slow=None):
    exp_dir = Path(exp_dir)
    labels = load_labels(exp_dir / "labels.csv")
    runs = {}
    for f in sorted(exp_dir.glob("*.csv")):
        if f.name == "labels.csv":
            continue
        raw = pd.read_csv(f)
        if raw.empty:
            continue
        r0 = raw.iloc[0]
        key = (str(r0["method"]), str(r0["detector"]), int(r0["seed"]), str(r0["strategy"]))
        runs[key] = join_labels(raw, labels)

    rows, blocks = [], []
    for (method, detector, seed, strategy), df in runs.items():
        on = find_onset(df, onset)
        row = {"method": method, "detector": detector, "strategy": strategy, "seed": seed}
        row.update(run_metrics(df, on, ref=ref, slow=slow))
        fz, tag = _find_frozen(runs, method, detector, seed)
        row.update(masking_score(df, fz, on, ref=ref, slow=slow))
        row["frozen_ref"] = tag
        rows.append(row)
        if fz is not None:
            b = masking_blocks(df, fz, on, n_blocks, ref=ref)
            if len(b):
                for k, v in zip(["method", "detector", "strategy", "seed"],
                                [method, detector, strategy, seed]):
                    b.insert(["method", "detector", "strategy", "seed"].index(k), k, v)
                blocks.append(b)
    per_run = pd.DataFrame(rows)
    if len(per_run):
        per_run = per_run.sort_values(KEYS + ["seed"]).reset_index(drop=True)
    blocks_df = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(
        columns=KEYS + ["seed", "block", "block_start_order", "block_end_order", "n_cycles",
                        "rise_adaptive", "rise_frozen", "masking_score"])
    return per_run, blocks_df


def mean_ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return NAN, NAN
    m = float(x.mean())
    if n < 2:
        return m, NAN
    return m, float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n))


def aggregate(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in per_run.groupby(KEYS, sort=True):
        row = dict(zip(KEYS, key))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_ci95"] = mean_ci95(g[m])
        miss = g["missed"].to_numpy(dtype=float)
        row["missed_count"] = int(np.nansum(miss)) if np.isfinite(miss).any() else NAN
        row["detection_delay_n"] = int(np.isfinite(g["detection_delay"].to_numpy(dtype=float)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def format_summary(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "(no runs)"
    def pm(m, c, d=2):
        if not np.isfinite(m):
            return "nan"
        return f"{m:.{d}f}" if not np.isfinite(c) else f"{m:.{d}f}+-{c:.{d}f}"
    lines = []
    for _, r in summary.iterrows():
        lines.append({
            "method": r["method"], "detector": r["detector"], "strategy": r["strategy"],
            "n": r["n_seeds"],
            "delay": pm(r["detection_delay_mean"], r["detection_delay_ci95"], 1),
            "missed": "nan" if not np.isfinite(r["missed_mean"]) else f"{r['missed_mean']:.2f}({r['missed_count']})",
            "FA/1000": pm(r["false_alarms_per_1000_mean"], r["false_alarms_per_1000_ci95"], 1),
            "AUROC": pm(r["auroc_mean"], r["auroc_ci95"], 3),
            "AUPRC": pm(r["auprc_mean"], r["auprc_ci95"], 3),
            "masking": pm(r["masking_score_mean"], r["masking_score_ci95"], 2),
            "mask_slow": pm(r.get("masking_score_slow_mean", NAN), r.get("masking_score_slow_ci95", NAN), 2),
            "FA/1000 ref": pm(r.get("false_alarms_per_1000_ref_mean", NAN),
                              r.get("false_alarms_per_1000_ref_ci95", NAN), 1),
        })
    return pd.DataFrame(lines).to_string(index=False)
