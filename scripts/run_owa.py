from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.oneway import (JointSpec, OneWayMonitor, fit_nuisance_gains, monitor_for,
                          robot_dissipation_indicators, robot_friction_indicators,
                          robot_friction_indicators_fixed)

FIXED = True
INDICATOR = "dissipation"

CSV = REPO / "results" / "csv"
CACHE = REPO / "results" / "cache_owa"
MODES = ["oneway", "frozen", "symmetric", "cusum"]
F1 = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103"]


def me_ad_specs(names):
    return [JointSpec(effort=names.index(f"tau{j}_torque"), vel=names.index(f"dq{j}_velocity"),
                      acc=names.index(f"ddq{j}_acceleration"), nuisance=[names.index(f"tau_mat{j}_model")])
            for j in range(1, 7)]


def load_me_ad_f1():
    from fmask.data import me_ad
    d = me_ad.load_split(labels="dataset_mid", ops=F1, n_stream_healthy=25, order="counter", channels="all")
    specs = me_ad_specs(d.channel_names)
    return d, specs, "E1f1_owa", REPO / "results/csv/E1f1_mid/labels.csv"


F2 = ["2000", "2100", "2200", "2300", "2400", "2500", "3000", "3100"]


def load_me_ad_f2():
    from fmask.data import me_ad
    d = me_ad.load_split(labels="dataset_mid", ops=F2, n_stream_healthy=25, order="counter", channels="all")
    specs = me_ad_specs(d.channel_names)
    return d, specs, "E13_meadf2_owa", REPO / "results/csv/E1f2_mid/labels.csv"


def load_nist():
    from fmask.data import nist
    d = nist.load_split(train_condition=0, window=125, calib_stride=25)
    n = d.channel_names
    specs = [JointSpec(effort=n.index(f"ACTUAL_JOINT_CURRENT_J{j}"), vel=n.index(f"ACTUAL_JOINT_VELOCITIES_J{j}"),
                       acc=n.index(f"TARGET_JOINT_ACCELERATIONS_J{j}"),
                       nuisance=[n.index(f"TARGET_JOINT_CURRENT_J{j}")]) for j in range(1, 7)]
    return d, specs, "E3_owa_nist", REPO / "results/csv/E3_nist/labels.csv"


KUKA_FILTER = True


def load_kuka():
    from fmask.data import kuka
    d = kuka.load_split(filter=KUKA_FILTER, stride=1, with_signals=False)
    return d, None, "E4_kuka_owa" + ("" if KUKA_FILTER else "_nofilter"), kuka.labels_table(d.stream)


DATASETS = {"me_ad_f1": load_me_ad_f1, "me_ad_f2": load_me_ad_f2, "nist": load_nist, "kuka": load_kuka}
SIGN_FLIP = {"me_ad_f1": True, "me_ad_f2": True, "nist": True, "kuka": False}


def indicators(name, loader):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}_{INDICATOR}{'' if FIXED else '_refit'}.npz"
    d, specs, exp, labels_src = loader()
    if name == "kuka":
        from fmask.data import kuka
        fit = list(d.train) + list(d.calib)
        h_fit, h_str = kuka.wear_indicators(fit), kuka.wear_indicators(d.stream)
        assert not SIGN_FLIP[name]
        t_fit = np.array([c.task_id for c in fit])
        t_str = np.array([c.task_id for c in d.stream])
        cid = np.array([c.cycle_id for c in d.stream])
        return d, exp, labels_src, h_fit, t_fit, h_str, t_str, cid
    if p.exists():
        z = np.load(p)
        return d, exp, labels_src, z["h_fit"], z["t_fit"], z["h_str"], z["t_str"], z["cid"]
    fit = list(d.train) + list(d.calib)
    if INDICATOR == "dissipation":
        gains = fit_nuisance_gains(d.train, specs)
        h_fit = robot_dissipation_indicators(fit, specs, gains)
        h_str = robot_dissipation_indicators(d.stream, specs, gains)
    elif FIXED:
        gains = fit_nuisance_gains(d.train, specs)
        h_fit = robot_friction_indicators_fixed(fit, specs, gains)
        h_str = robot_friction_indicators_fixed(d.stream, specs, gains)
    else:
        h_fit = robot_friction_indicators(fit, specs)
        h_str = robot_friction_indicators(d.stream, specs)
    sign = np.sign(np.nanmean(h_fit, 0)) if SIGN_FLIP[name] else np.ones(h_fit.shape[1])
    sign[sign == 0] = 1
    h_fit, h_str = h_fit * sign, h_str * sign
    t_fit = np.array([c.task_id for c in fit])
    t_str = np.array([c.task_id for c in d.stream])
    cid = np.array([c.cycle_id for c in d.stream])
    np.savez(p, h_fit=h_fit, t_fit=t_fit, h_str=h_str, t_str=t_str, cid=cid, sign=sign)
    return d, exp, labels_src, h_fit, t_fit, h_str, t_str, cid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--modes", nargs="*", default=MODES)
    ap.add_argument("--no-filter", action="store_true", help="kuka: sensitivity analysis without the temperature filter")
    ap.add_argument("--pool-tasks", action="store_true", help="ignore task ids (one reference)")
    ap.add_argument("--temp-covariate", action="store_true",
                    help="kuka: explain-or-ratchet on temp_j3 residuals (notes/kuka_temp_protocol.md)")
    ap.add_argument("--out", default=None, help="experiment folder name (default from the dataset)")
    ap.add_argument("--peer", action="store_true",
                    help="E12 RATCHET-P: monitor per-joint peer contrasts (strategy suffix _peer)")
    ap.add_argument("--r2-floor", type=float, default=None, help="E26: reference floor c (slow-EWMA sd units)")
    ap.add_argument("--r2-floor-z", type=float, default=None, help="E32: reference floor in calibration-sd units")
    ap.add_argument("--cusum-k", type=float, default=0.5, help="E34: CUSUM allowance k (default 0.5)")
    ap.add_argument("--r2-rearm", choices=["slow", "all"], default="slow",
                    help="E29: restart the slow smoother (default) or all smoothers at the mid level after an alarm")
    ap.add_argument("--r2-spans", type=int, nargs=3, default=None,
                    help="E21: RATCHET-2 fast/mid/slow spans (default 5 25 100); use a separate --out folder")
    ap.add_argument("--scales", type=float, nargs="+", default=None,
                    help="E17: also write runs with every threshold scaled by each c (strategy suffix _c<c>)")
    ap.add_argument("--augment", action="store_true",
                    help="E16 RATCHET-2X: monitor joint signals AND their peer contrasts together (suffix _aug)")
    a = ap.parse_args()
    global KUKA_FILTER
    KUKA_FILTER = not a.no_filter
    d, exp, labels_src, h_fit, t_fit, h_str, t_str, cid = indicators(a.dataset, DATASETS[a.dataset])
    if a.temp_covariate:
        from fmask.oneway import covariate_residuals
        assert a.dataset == "kuka", "--temp-covariate is defined for kuka only"
        fit = list(d.train) + list(d.calib)
        c_fit = np.array([c.meta["temp_j3"] for c in fit], float)
        c_str = np.array([c.meta["temp_j3"] for c in d.stream], float)
        h_fit, h_str, B = covariate_residuals(h_fit, t_fit, c_fit, h_str, t_str, c_str)
        print("temperature slopes b (task x indicator, clipped to <= 0):\n", np.round(B, 4), flush=True)
    suf = ""
    if a.peer:
        from fmask.oneway import PeerContrast
        assert a.dataset != "kuka", "--peer needs per-joint indicators (kuka has 3 different indicators)"
        pc = PeerContrast().fit(h_fit, t_fit)
        h_fit, h_str, suf = pc.transform(h_fit, t_fit), pc.transform(h_str, t_str), "_peer"
    if a.augment:
        from fmask.oneway import PeerContrast
        assert a.dataset != "kuka", "--augment needs per-joint indicators"
        pc = PeerContrast().fit(h_fit, t_fit)
        h_fit, h_str, suf = (np.hstack([h_fit, pc.transform(h_fit, t_fit)]),
                             np.hstack([h_str, pc.transform(h_str, t_str)]), "_aug")
    if a.out:
        exp = a.out
    if a.pool_tasks:
        t_fit, t_str, exp = np.zeros_like(t_fit), np.zeros_like(t_str), exp + "_pooled"
    out = CSV / exp
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(labels_src, pd.DataFrame):
        labels_src.to_csv(out / "labels.csv", index=False)
    elif labels_src is not None and Path(labels_src).exists():
        shutil.copy(labels_src, out / "labels.csv")
    for mode in a.modes:
        for seed in a.seeds:
            mon = monitor_for(mode, seed)
            if a.r2_spans:
                mon.r2_spans = tuple(a.r2_spans)
            if a.r2_floor is not None:
                mon.r2_floor = a.r2_floor
            mon.r2_rearm = a.r2_rearm
            mon.cusum_k = a.cusum_k
            mon.r2_floor_z = a.r2_floor_z
            mon.fit(h_fit, t_fit, horizon=len(h_str), task_stream=t_str)
            h0, t0 = (None if mon.h_ch is None else mon.h_ch.copy()), mon.threshold
            for c in (a.scales or [None]):
                cs = "" if c is None else f"_c{c:g}"
                if c is not None:
                    if h0 is not None:
                        mon.h_ch = c * h0
                    else:
                        mon.threshold = c * t0
                s, al = mon.run(h_str, t_str)
                pd.DataFrame({"method": "owa", "detector": "phys", "strategy": mode + suf + cs, "seed": seed,
                              "cycle_id": cid, "task_id": t_str, "score": s, "alarm": al,
                              "alarm_col": getattr(mon, "alarm_col", np.full(len(al), -1)),
                              "alarm_rate": getattr(mon, "alarm_rate", np.full(len(al), np.nan))}
                             ).to_csv(out / f"owa__phys__{mode}{suf}{cs}__seed{seed}.csv", index=False)
                print(f"{exp} {mode}{suf}{cs} seed{seed}: thr {mon.threshold:.2f}, db {mon.db_delta:.3f}, "
                      f"alarms {al.sum()}", flush=True)


if __name__ == "__main__":
    main()
