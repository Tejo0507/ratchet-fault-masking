from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fmask.stream import load_dataset, prepare, run_one

ONSET = 100
SLOPES = [0.0, 0.0005, 0.001, 0.002, 0.005]
STRATS = ["frozen", "finetune", "adabn", "guard", "guard_gap"]
TASK_KW = dict(n_tasks=3, offset_std=0.5, speed_range=0.1)


def main():
    base = load_dataset("voraus")
    print(f"train {len(base.train)} calib {len(base.calib)} stream {len(base.stream)} "
          f"C={len(base.channel_names)} ramp channels={len(base.effort_idx)}", flush=True)
    rows = []
    for tasks in (0, 40):
        for slope in SLOPES:
            data = prepare(base, slope, ONSET, task_segment=tasks, **TASK_KW)
            exp = f"sanity_core_seg{tasks}_slope{slope}"
            for st in STRATS:
                df, _, strat, sec = run_one(data, "ae", st, 0, exp)
                a = df.alarm.values
                pre = int(a[:ONSET].sum())
                post = np.flatnonzero(a[ONSET:])
                delay = int(post[0]) if (slope > 0 and len(post)) else None
                rows.append((tasks, slope, st, pre, int(a[ONSET:].sum()), delay))
                print(f"seg={tasks} slope={slope} {st}: pre-onset FA={pre} post alarms={a[ONSET:].sum()} "
                      f"delay={delay} ({sec:.0f}s)", flush=True)
    print("\n| task changes | slope (std/cycle) | strategy | false alarms before onset (of %d) "
          "| alarms after onset (of %d) | delay to first alarm |" % (ONSET, len(base.stream) - ONSET))
    print("|---|---|---|---|---|---|")
    for t, s, st, pre, post, d in rows:
        print(f"| {'every %d' % t if t else 'none'} | {s} | {st} | {pre} | {post} | "
              f"{'-' if s == 0 else ('missed' if d is None else d)} |")


if __name__ == "__main__":
    main()
