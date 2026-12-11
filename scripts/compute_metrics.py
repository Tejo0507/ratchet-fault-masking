from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_metrics():
    try:
        from fmask import metrics
        return metrics
    except Exception:
        spec = importlib.util.spec_from_file_location("fmask_metrics", REPO / "src" / "fmask" / "metrics.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["fmask_metrics"] = mod
        spec.loader.exec_module(mod)
        return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--root", default="results", help="results root (relative paths resolve against the repo root)")
    ap.add_argument("--onset", type=int, default=None, help="explicit fault onset (stream order); default: first label-1 cycle")
    ap.add_argument("--blocks", type=int, default=10, help="number of blocks for time-resolved masking")
    ap.add_argument("--ref", choices=["label0", "pre"], default="label0",
                    help="healthy reference: all label-0 cycles (default) or label-0 cycles before onset")
    ap.add_argument("--slow-time", nargs=2, type=float, metavar=("LO", "HI"), default=None,
                    help="slow phase = LO <= time_key < HI, label != 1 (needs a time_key column in labels.csv)")
    a = ap.parse_args(argv)

    M = _load_metrics()
    root = Path(a.root)
    if not root.is_absolute():
        root = REPO / root
    exp_dir = root / "csv" / a.experiment
    if not (exp_dir / "labels.csv").exists():
        print(f"error: {exp_dir / 'labels.csv'} not found", file=sys.stderr)
        return 1

    slow = None
    if a.slow_time is not None:
        if "time_key" not in M.load_labels(exp_dir / "labels.csv").columns:
            print(f"error: --slow-time needs a time_key column in {exp_dir / 'labels.csv'}", file=sys.stderr)
            return 1
        slow = ("time_key", a.slow_time[0], a.slow_time[1])
    per_run, blocks = M.compute_experiment(exp_dir, onset=a.onset, n_blocks=a.blocks, ref=a.ref, slow=slow)
    if per_run.empty:
        print(f"error: no method CSVs in {exp_dir}", file=sys.stderr)
        return 1
    summary = M.aggregate(per_run)

    out = root / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(out / f"{a.experiment}_per_run.csv", index=False)
    summary.to_csv(out / f"{a.experiment}_summary.csv", index=False)
    blocks.to_csv(out / f"{a.experiment}_masking_blocks.csv", index=False)

    print(f"{a.experiment}: {len(per_run)} runs, {len(summary)} configs -> {out}")
    print(M.format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
