from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly, welch
from scipy.stats import kurtosis

ARTICLE = "https://api.figshare.com/v2/articles/27368490"
BANDS = [(10, 100), (100, 300), (300, 600), (600, 1000), (1000, 2000), (2000, 3500), (3500, 5000)]
FEAT_NAMES = ["rms", "kurt", "crest"] + [f"bp{lo}_{hi}" for lo, hi in BANDS]


def data_root() -> Path:
    return Path(os.environ.get("FMASK_DATA") or Path(__file__).resolve().parents[1] / "data") / "kuka_awt"


def list_files() -> list[dict]:
    with urllib.request.urlopen(ARTICLE, timeout=60) as r:
        art = json.load(r)
    return [f for f in art["files"] if f["name"].endswith(".zip")]


def acc_features(x: np.ndarray, fs: float) -> np.ndarray:
    out = []
    nper = int(min(len(x), 4096))
    f, p = welch(x, fs=fs, nperseg=nper, axis=0)
    for c in range(x.shape[1]):
        v = x[:, c] - x[:, c].mean()
        rms = float(np.sqrt(np.mean(v ** 2)))
        row = [rms, float(kurtosis(v)), float(np.max(np.abs(v)) / (rms + 1e-12))]
        for lo, hi in BANDS:
            m = (f >= lo) & (f < hi)
            row.append(float(np.trapezoid(p[m, c], f[m])) if m.any() else np.nan)
        out.append(row)
    return np.asarray(out, dtype=np.float32)


def reduce_mat(raw: bytes) -> dict:
    m = sio.loadmat(io.BytesIO(raw), squeeze_me=True, struct_as_record=False)
    key = [k for k in m if not k.startswith("__")][0]
    s = m[key]
    props = np.asarray(s.Props, dtype=float)
    fs_acc = float(props[0])
    up, down = (5, 128) if round(fs_acc) == 25600 else (25, 256)
    out = {"name": np.array(key), "props": props.astype(np.float32)}
    for j in ("Joint_2", "Joint_3"):
        J = getattr(s, j)
        for sp in ("Speed_10", "Speed_50", "Speed_100"):
            seg = getattr(J, sp)
            acc = np.asarray(seg.Acc, dtype=np.float64)
            tag = f"{j[-1]}_{sp.split('_')[1]}"
            out[f"curr_{tag}"] = np.asarray(seg.Curr, dtype=np.float32)
            out[f"rtd_{tag}"] = np.nanmean(np.atleast_2d(np.asarray(seg.RTD, dtype=float)), axis=0).astype(np.float32)
            out[f"accf_{tag}"] = acc_features(acc, fs_acc)
            out[f"acc1k_{tag}"] = resample_poly(acc, up, down, axis=0).astype(np.float16)
    return out


def worker(url: str, members: list[str], outdir: Path, log, lock, stats) -> None:
    from remotezip import RemoteZip

    with RemoteZip(url) as z:
        for name in members:
            dst = outdir / (Path(name).stem + ".npz")
            if dst.exists():
                continue
            raw = None
            for attempt in range(4):
                try:
                    raw = z.read(name)
                    break
                except Exception as e:
                    with lock:
                        log.write(f"retry {attempt} {name}: {e!r}\n")
                        log.flush()
                    time.sleep(5 * (attempt + 1))
            if raw is None:
                with lock:
                    log.write(f"FAILED download {name}\n")
                    log.flush()
                continue
            for attempt in range(1):
                try:
                    red = reduce_mat(raw)
                    tmp = dst.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, **red)
                    os.replace(tmp, dst)
                    with lock:
                        stats["n"] += 1
                        stats["bytes"] += len(raw)
                    break
                except Exception as e:
                    with lock:
                        log.write(f"FAILED reduce {name}: {e!r}\n")
                        log.flush()


def proc_job(jobs: list[tuple[str, str]], outdir: str, logpath: str, threads: int) -> tuple[int, int]:
    outdir_p = Path(outdir)
    log = open(logpath, "a", encoding="utf-8")
    lock = threading.Lock()
    stats = {"n": 0, "bytes": 0}
    by_url: dict[str, list[str]] = {}
    for url, name in jobs:
        by_url.setdefault(url, []).append(name)
    tasks = []
    for url, names in by_url.items():
        for i in range(threads):
            if names[i::threads]:
                tasks.append((url, names[i::threads]))
    with ThreadPoolExecutor(threads) as ex:
        for fu in as_completed([ex.submit(worker, u, c, outdir_p, log, lock, stats) for u, c in tasks]):
            fu.result()
    log.close()
    return stats["n"], stats["bytes"]


def main_parallel(args) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from remotezip import RemoteZip

    root = data_root()
    outdir = root / "extracted"
    outdir.mkdir(parents=True, exist_ok=True)
    files = list_files()
    if args.months:
        files = [f for f in files if f["name"][:-4] in args.months]
    logpath = root / "extract_log.txt"
    man, todo = [], []
    for f in files:
        with RemoteZip(f["download_url"]) as z:
            names = sorted(i.filename for i in z.infolist() if i.filename.endswith(".mat"))
        man += [(f["name"], n) for n in names]
        todo += [(f["download_url"], n) for n in names[args.offset:: args.stride]
                 if not (outdir / (Path(n).stem + ".npz")).exists()]
    with open(logpath, "a", encoding="utf-8") as log:
        log.write(f"{time.ctime()} parallel run: {len(todo)} files to do, "
                  f"{args.procs} procs x {args.workers} threads\n")
    t0 = time.time()
    shares = [todo[i:: args.procs] for i in range(args.procs)]
    n = b = 0
    with ProcessPoolExecutor(args.procs) as ex:
        futs = [ex.submit(proc_job, s, str(outdir), str(logpath), args.workers) for s in shares if s]
        for fu in as_completed(futs):
            dn, db = fu.result()
            n, b = n + dn, b + db
    dt = time.time() - t0
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["zip", "member"])
        w.writerows(man)
    with open(logpath, "a", encoding="utf-8") as log:
        log.write(f"{time.ctime()} ALL DONE (parallel): {n} files, {b / 1e9:.1f} GB, "
                  f"{b / 1e6 / max(dt, 1):.1f} MB/s\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--months", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=1, help="take every k-th file (coarse first pass)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--procs", type=int, default=0,
                    help="processes for a global work list (0 = legacy per-month threads)")
    args = ap.parse_args()
    if args.procs > 0:
        return main_parallel(args)
    from remotezip import RemoteZip

    root = data_root()
    outdir = root / "extracted"
    outdir.mkdir(parents=True, exist_ok=True)
    files = list_files()
    if args.months:
        files = [f for f in files if f["name"][:-4] in args.months]
    log = open(root / "extract_log.txt", "a", encoding="utf-8")
    lock = threading.Lock()
    stats = {"n": 0, "bytes": 0}
    t0 = time.time()
    man = []
    for f in files:
        with RemoteZip(f["download_url"]) as z:
            names = [i.filename for i in z.infolist() if i.filename.endswith(".mat")]
        man += [(f["name"], n) for n in names]
        names_sorted = sorted(names)
        todo = [n for n in names_sorted[args.offset:: args.stride]
                if not (outdir / (Path(n).stem + ".npz")).exists()]
        log.write(f"{time.ctime()} {f['name']}: {len(names)} files, {len(todo)} to do\n")
        log.flush()
        chunks = [todo[i:: args.workers] for i in range(args.workers)]
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(worker, f["download_url"], c, outdir, log, lock, stats) for c in chunks if c]
            for fu in as_completed(futs):
                fu.result()
        dt = time.time() - t0
        log.write(f"{time.ctime()} done {f['name']}; total {stats['n']} files, "
                  f"{stats['bytes'] / 1e9:.1f} GB, {stats['bytes'] / 1e6 / max(dt, 1):.1f} MB/s\n")
        log.flush()
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["zip", "member"])
        w.writerows(man)
    log.write(f"{time.ctime()} ALL DONE\n")
    log.close()


if __name__ == "__main__":
    sys.exit(main())
