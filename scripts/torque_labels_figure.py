from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "pdf.fonttype": 42})
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from fmask.data import me_ad

F1 = ["1050", "1051", "1052", "1053", "1100", "1101", "1102", "1103"]
CH = "tau3_torque"


def main() -> int:
    cs = me_ad.load_stream(ops=F1, channels=[CH], labels="dataset_mid", n_stream_healthy=25, order="counter")
    rows = []
    for c in cs:
        x = np.asarray(c.signals, float)[:, 0]
        rows.append(dict(op=c.meta["op"], tk=c.meta["time_key"], split=c.meta["split"],
                         label=int(c.label), rms=float(np.sqrt(np.mean(x ** 2)))))
    d = pd.DataFrame(rows)
    st = d[d.split == "stream"]
    lo, hi = me_ad.MID_LO, me_ad.MID_HI
    out = []
    fig, axes = plt.subplots(2, 4, figsize=(180 / 25.4, 105 / 25.4), sharex=True)
    for ax, op in zip(axes.ravel(), F1):
        o = st[st.op == op].sort_values("tk")
        ref = o[o.label == 0].rms
        slow = o[(o.label == -1) & (o.tk >= hi)].rms
        last = slow.tail(max(1, len(slow) // 5))
        fin = o[o.label == 1].rms
        sd = ref.std(ddof=1)
        out.append(dict(op=op, n_ref=len(ref), n_slow=len(slow), n_final=len(fin),
                        ref_median=ref.median(), slow_median=slow.median(), final_median=fin.median(),
                        ref_sd=sd, slow_shift_sd=(slow.median() - ref.median()) / sd,
                        slow_last_fifth_shift_sd=(last.median() - ref.median()) / sd,
                        final_shift_sd=(fin.median() - ref.median()) / sd))
        ax.axvspan(lo, hi, color="#BDBDBD", alpha=0.35, lw=0)
        ax.axvspan(hi, o[o.label == 1].tk.min(), color="#9ECAE1", alpha=0.45, lw=0)
        ax.axvspan(o[o.label == 1].tk.min(), 1.0, color="#E3B5CC", alpha=0.6, lw=0)
        ax.plot(o.tk, o.rms, ".", ms=1.2, color="0.55", rasterized=True)
        ax.plot(o.tk, o.rms.rolling(50, center=True, min_periods=10).median(), color="k", lw=1)
        q = o.rms.quantile([0.005, 0.995]).to_numpy()
        ax.set_ylim(q[0] - 2, q[1] + 2)
        ax.set_title(f"Operation {op}", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time key", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("Joint-3 torque RMS (N m)", fontsize=8)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#BDBDBD", alpha=0.35, label="Healthy reference window"),
                        Patch(color="#9ECAE1", alpha=0.45, label="Slow-wear phase"),
                        Patch(color="#E3B5CC", alpha=0.6, label="Failure phase")],
               loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figdir = REPO / "paper" / "figures"
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"figS1_mead_f1_torque_labels.{ext}", dpi=300)
    t = pd.DataFrame(out)
    t.to_csv(REPO / "results" / "metrics" / "torque_labels_f1.csv", index=False)
    print(t.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
