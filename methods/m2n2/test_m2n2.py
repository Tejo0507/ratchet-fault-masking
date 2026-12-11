import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

from fmask.data.common import Cycle
from m2n2_cycle import M2N2Config, run_m2n2
from m2n2_model import M2N2MLP, EMADetrender, timestep_scores


def _cycles(n, start, offset_from=None, offset=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, 80)
    out = []
    for i in range(n):
        x = np.stack([np.sin(t), np.cos(2 * t), 0.5 * np.sin(3 * t)], 1)
        x = x + 0.05 * rng.standard_normal(x.shape)
        if offset_from is not None and i >= offset_from:
            x = x + offset
        out.append(Cycle(x.astype(np.float32), start + i, 0, int(offset_from is not None and i >= offset_from),
                         i, {}))
    return out


CFG = M2N2Config(L=64, window=8, latent=8, epochs=60, gamma=0.9, threads=2)


def test_detrender_ema():
    d = EMADetrender(2, gamma=0.5)
    d.update(torch.ones(1, 4, 2) * 4.0)
    assert torch.allclose(d.mean, torch.full((1, 1, 2), 2.0))
    m = M2N2MLP(4, 2, latent=2, detrend=True)
    assert timestep_scores(m, torch.zeros(3, 4, 2)).shape == (3, 4)


def test_detrending_absorbs_level_shift_and_update_runs():
    train, calib = _cycles(60, 0, seed=1), _cycles(20, 60, seed=2)
    stream = _cycles(40, 80, offset_from=10, offset=1.5, seed=3)
    out = {}
    for strat in ("m2n2_static", "m2n2", "m2n2_notrend"):
        s, a, info = run_m2n2(train, calib, stream, CFG, 0, strat)
        assert s.shape == a.shape == (40,) and np.isfinite(s).all()
        out[strat] = (s, a, info)
    a_static = out["m2n2_static"][1]
    assert a_static[10:13].any()
    assert a_static[-10:].sum() <= 1
    assert out["m2n2_notrend"][1][-10:].all()
    assert 0.0 <= out["m2n2"][2]["frac_points_updated"] <= 1.0
