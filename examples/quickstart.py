from __future__ import annotations

import numpy as np

from fmask.oneway import OneWayMonitor, PeerContrast

rng = np.random.default_rng(0)
n_cal, n_stream, n_joints = 400, 1200, 6

task_cal = rng.integers(0, 2, n_cal)
task_str = rng.integers(0, 2, n_stream)
h_cal = rng.normal(size=(n_cal, n_joints)) + task_cal[:, None]
h_str = rng.normal(size=(n_stream, n_joints)) + task_str[:, None]

h_str[600:] -= 1.0
wear_start, slope = 700, 0.003
h_str[wear_start:, 2] += slope * np.arange(n_stream - wear_start)

peers = PeerContrast().fit(h_cal, task_cal)
x_cal = np.hstack([h_cal, peers.transform(h_cal, task_cal)])
x_str = np.hstack([h_str, peers.transform(h_str, task_str)])

monitor = OneWayMonitor(mode="ratchet2", r2_rearm="all", seed=0)
monitor.fit(x_cal, task_cal, horizon=n_stream, task_stream=task_str)
score, alarm = monitor.run(x_str, task_str)

alarms = np.flatnonzero(alarm > 0)
print(f"false alarms before the wear starts: {np.sum(alarms < wear_start)}")
late = alarms[alarms >= wear_start]
if late.size:
    first = late[0]
    column = monitor.cols[monitor.alarm_col[first]]
    kind = "peer contrast" if column >= n_joints else "friction indicator"
    print(f"wear detected {first - wear_start} cycles after it started")
    print(f"alarm raised by the {kind} of joint {column % n_joints + 1}")
else:
    print("wear not detected within the stream")

for mode, name in [("symmetric", "self-updating reference"), ("frozen", "fixed reference")]:
    other = OneWayMonitor(mode=mode, seed=0)
    other.fit(h_cal, task_cal, horizon=n_stream, task_stream=task_str)
    _, other_alarm = other.run(h_str, task_str)
    hits = np.flatnonzero(np.asarray(other_alarm) > 0)
    early, wear = hits[hits < wear_start], hits[hits >= wear_start]
    found = f"wear detected after {wear[0] - wear_start} cycles" if wear.size else "wear missed"
    print(f"{name}: {early.size} alarms before the wear, {found}")
