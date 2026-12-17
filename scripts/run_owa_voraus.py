from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import run_e2
from fmask.oneway import (JointSpec, PeerContrast, fit_nuisance_gains, monitor_for,
                          robot_dissipation_indicators)
from fmask.stream import load_dataset

MODES = ["oneway", "frozen", "symmetric", "cusum"]


def specs(names):
    return [JointSpec(effort=names.index(f"motor_torque_{j}"), vel=names.index(f"target_velocity_{j}"),
                      acc=names.index(f"target_acceleration_{j}"),
                      nuisance=[names.index(f"torque_sensor_a_{j}")]) for j in range(1, 7)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="E2F_ramp")
    ap.add_argument("--shape", default="friction")
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--horizon", type=int, default=None, help="cycles after onset (E2L-style long stream)")
    ap.add_argument("--slopes", type=float, nargs="+", default=run_e2.SLOPES)
    ap.add_argument("--conditions", nargs="+", default=list(run_e2.CONDITIONS))
    ap.add_argument("--modes", nargs="+", default=MODES, help="also: coxstuart, coxstuart_w200")
    ap.add_argument("--dip", type=float, default=0.0,
                    help="E7: harmless downward step of this many calibration SDs on every indicator")
    ap.add_argument("--dip-at", type=int, default=20, help="E7: stream cycle index where the dip starts")
    ap.add_argument("--recover-at", type=int, default=None,
                    help="E7 control: stream cycle index where the dip is undone (harmless return)")
    ap.add_argument("--bump", type=float, default=0.0,
                    help="E8: harmless temporary rise of this many calibration SDs on every indicator")
    ap.add_argument("--bump-at", type=int, default=150, help="E8: stream cycle index where the bump starts")
    ap.add_argument("--bump-len", type=int, default=50, help="E8: bump length in cycles")
    ap.add_argument("--onset", type=int, default=None, help="wear onset (stream cycle index); default run_e2.ONSET")
    ap.add_argument("--span", type=int, default=None, help="sensitivity runs: EWMA smoothing span (default 25)")
    ap.add_argument("--r2-floor", type=float, default=None, help="E26: reference floor c (slow-EWMA sd units)")
    ap.add_argument("--r2-floor-z", type=float, default=None, help="E32: reference floor in calibration-sd units")
    ap.add_argument("--cusum-k", type=float, default=0.5, help="E34: CUSUM allowance k (default 0.5)")
    ap.add_argument("--fit-horizon", type=int, default=None, help="E36: bootstrap horizon of the thresholds (default: stream length)")
    ap.add_argument("--r2-rearm", choices=["slow", "all"], default="slow",
                    help="E29: restart the slow smoother (default) or all smoothers at the mid level after an alarm")
    ap.add_argument("--r2-spans", type=int, nargs=3, default=None,
                    help="E21: RATCHET-2 fast/mid/slow spans (default 5 25 100); write to a separate --out folder")
    ap.add_argument("--beta", type=float, default=None, help="sensitivity runs: familywise false-alarm level (default 0.05)")
    ap.add_argument("--stream-seed", type=int, default=None,
                    help="replicated runs: independent block-bootstrap realisation of the healthy stream")
    ap.add_argument("--peer", action="store_true", help="E12 RATCHET-P: monitor peer contrasts (strategy suffix _peer)")
    ap.add_argument("--augment", action="store_true",
                    help="E16 RATCHET-2X: monitor joint signals AND their peer contrasts together (suffix _aug)")
    ap.add_argument("--wear-joints", type=int, nargs="+", default=None, help="E12: friction ramp in these joints only")
    ap.add_argument("--dip-jitter", type=float, default=0.0,
                    help="E12: each joint's dip times a factor drawn from U[1-X, 1+X] (stream seed)")
    a = ap.parse_args()
    if a.wear_joints:
        run_e2.WEAR_JOINTS = tuple(a.wear_joints)
    run_e2.STREAM_SEED = a.stream_seed
    run_e2.SHAPE = a.shape
    run_e2.HORIZON = a.horizon
    root = REPO / "results" / "csv" / a.out
    base = load_dataset("voraus")
    sp = specs(base.channel_names)
    gains = fit_nuisance_gains(base.train, sp)
    fit = list(base.train) + list(base.calib)
    h_fit = robot_dissipation_indicators(fit, sp, gains)
    sign = np.sign(np.nanmean(h_fit, 0))
    sign[sign == 0] = 1
    h_fit = h_fit * sign
    t_fit = np.array([c.task_id for c in fit])
    for cond in a.conditions:
        for slope in a.slopes:
            name = run_e2.set_name(cond, slope)
            onset = a.onset if a.onset is not None else run_e2.ONSET
            data = run_e2.make_stream(base, cond, slope, onset=onset, horizon=a.horizon)
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "labels.csv").exists():
                run_e2.write_labels(data, d, slope)
            h = robot_dissipation_indicators(data.stream, sp, gains) * sign
            t = np.array([c.task_id for c in data.stream])
            if a.dip:
                end = a.recover_at if a.recover_at is not None else len(h)
                jit = np.ones(h.shape[1])
                if a.dip_jitter:
                    jit = np.random.default_rng(1000 + (a.stream_seed or 0)).uniform(
                        1 - a.dip_jitter, 1 + a.dip_jitter, h.shape[1])
                for task in np.unique(t):
                    sd = np.nanstd(h_fit[t_fit == task], 0) if (t_fit == task).any() else np.nanstd(h_fit, 0)
                    rows = np.where(t == task)[0]
                    rows = rows[(rows >= a.dip_at) & (rows < end)]
                    h[rows] -= a.dip * sd * jit
                lab = pd.read_csv(d / "labels.csv")
                lab["dip_std"] = [a.dip if a.dip_at <= i < end else 0.0 for i in range(len(lab))]
                lab.to_csv(d / "labels.csv", index=False)
            if a.bump:
                for task in np.unique(t):
                    sd = np.nanstd(h_fit[t_fit == task], 0) if (t_fit == task).any() else np.nanstd(h_fit, 0)
                    rows = np.where(t == task)[0]
                    rows = rows[(rows >= a.bump_at) & (rows < a.bump_at + a.bump_len)]
                    h[rows] += a.bump * sd
                lab = pd.read_csv(d / "labels.csv")
                lab["bump_std"] = [a.bump if a.bump_at <= i < a.bump_at + a.bump_len else 0.0
                                   for i in range(len(lab))]
                lab.to_csv(d / "labels.csv", index=False)
            cid = np.array([c.cycle_id for c in data.stream])
            hf, hs, suf = h_fit, h, ""
            if a.peer:
                pc = PeerContrast().fit(h_fit, t_fit)
                hf, hs, suf = pc.transform(h_fit, t_fit), pc.transform(h, t), "_peer"
            if a.augment:
                pc = PeerContrast().fit(h_fit, t_fit)
                hf = np.hstack([h_fit, pc.transform(h_fit, t_fit)])
                hs, suf = np.hstack([h, pc.transform(h, t)]), "_aug"
            for mode in a.modes:
                for seed in a.seeds:
                    mon = monitor_for(mode, seed, a.span, a.beta)
                    if a.r2_spans:
                        mon.r2_spans = tuple(a.r2_spans)
                    if a.r2_floor is not None:
                        mon.r2_floor = a.r2_floor
                    mon.r2_rearm = a.r2_rearm
                    mon.cusum_k = a.cusum_k
                    mon.r2_floor_z = a.r2_floor_z
                    mon.fit(hf, t_fit, a.fit_horizon or len(hs), t)
                    s, al = mon.run(hs, t)
                    if mode == "oneway_db":
                        print(f"{name} {mode} seed{seed}: thr {mon.threshold:.2f} db {mon.db_delta:.3f} "
                              f"alarms {al.sum()}", flush=True)
                    pd.DataFrame({"method": "owa", "detector": "phys", "strategy": mode + suf, "seed": seed,
                                  "cycle_id": cid, "task_id": t, "score": s, "alarm": al,
                              "alarm_col": getattr(mon, "alarm_col", np.full(len(al), -1)),
                              "alarm_rate": getattr(mon, "alarm_rate", np.full(len(al), np.nan))}
                                 ).to_csv(d / f"owa__phys__{mode}{suf}__seed{seed}.csv", index=False)
            print(name, "done", flush=True)


if __name__ == "__main__":
    main()
