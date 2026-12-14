from __future__ import annotations

import sys
import time

import numpy as np

import run_owa as R
from fmask.oneway import OneWayMonitor, PeerContrast


def main():
    d, exp, labels_src, h_fit, t_fit, h_str, t_str, cid = R.indicators("me_ad_f1", R.DATASETS["me_ad_f1"])
    t0 = time.perf_counter()
    pc = PeerContrast().fit(h_fit, t_fit)
    hf = np.hstack([h_fit, pc.transform(h_fit, t_fit)])
    hs = np.hstack([h_str, pc.transform(h_str, t_str)])
    t_peer = time.perf_counter() - t0
    t0 = time.perf_counter()
    mon = OneWayMonitor(mode="ratchet2", seed=0).fit(hf, t_fit, len(hs), t_str)
    t_fit_s = time.perf_counter() - t0
    reps = 3
    t0 = time.perf_counter()
    for _ in range(reps):
        mon.run(hs, t_str)
    t_run = (time.perf_counter() - t0) / reps
    n, m = hs.shape
    print(f"stream {n} cycles x {m} columns ({len(np.unique(t_str))} tasks); calibration B = {mon.n_boot}")
    print(f"peer transform: {t_peer:.2f} s total")
    print(f"calibration (one-off): {t_fit_s:.1f} s")
    print(f"monitoring: {t_run:.2f} s for the stream = {1e6 * t_run / n:.0f} microseconds per cycle "
          f"(pure-Python loop, one CPU core)")
    print(f"state per task: {3 * m + m} floats")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
