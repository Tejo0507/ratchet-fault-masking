from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mvtflow_cycle import MVTFlowConfig, run_mvtflow, score, train_model
from mvtflow_model import FlowConfig, NormalizingFlow
from fmask.data.common import Cycle


def _cycles(n, rng, start=0, shift=0.0, lengths=(40, 60)):
    out = []
    for i in range(n):
        T = int(rng.integers(*lengths))
        t = np.linspace(0, 2 * np.pi, T)
        x = np.stack([np.sin(t + k) for k in range(6)], 1) + 0.05 * rng.standard_normal((T, 6))
        x[:, 3:] += shift
        out.append(Cycle(x.astype(np.float32), start + i, 0, int(shift != 0), start + i))
    return out


def test_replicate_conv_matches_official():
    from mvtflow_model import _conv
    torch.manual_seed(0)
    ours = _conv(4, 8, 13, 2)
    ref = torch.nn.Conv1d(4, 8, 13, dilation=2, padding="same", padding_mode="replicate")
    ref.load_state_dict(ours.state_dict())
    x = torch.randn(2, 4, 50)
    assert torch.allclose(ours(x), ref(x), atol=1e-6)


def test_invertible_and_logdet():
    torch.manual_seed(0)
    for C in (6, 5):
        m = NormalizingFlow(C, FlowConfig(), seed=0).double()
        x = torch.randn(3, C, 30, dtype=torch.double)
        z, ld = m(x)
        xr, ldr = m(z, rev=True)
        assert torch.allclose(x, xr, atol=1e-8) and torch.allclose(ld, -ldr, atol=1e-8)
        xs = torch.randn(1, C, 4, dtype=torch.double)
        J = torch.autograd.functional.jacobian(lambda v: m(v.view(1, C, 4))[0].flatten(), xs.flatten())
        assert abs(torch.linalg.slogdet(J)[1].item() - m(xs)[1].sum().item()) < 1e-6


def test_stream_scores_and_strategies():
    rng = np.random.default_rng(0)
    train, calib = _cycles(64, rng), _cycles(32, rng, 64)
    stream = _cycles(30, rng, 96) + _cycles(10, rng, 126, shift=2.0)
    cfg = MVTFlowConfig(epochs=8, milestones="6", update_every=10, window=20, ft_epochs=1, device="cpu")
    s, al, info = run_mvtflow(train, calib, stream, cfg, seed=0, strategy="frozen")
    assert s.shape == (40,) and np.isfinite(s).all()
    assert s[30:].mean() > s[:30].mean() + 1.0 and al[30:].mean() > 0.9 and al[:30].mean() < 0.2
    s2, _, _ = run_mvtflow(train, calib, stream, cfg, seed=0, strategy="frozen")
    assert np.allclose(s, s2)
    s3, al3, _ = run_mvtflow(train, calib, stream, cfg, seed=0, strategy="finetune")
    assert np.allclose(s3[:10], s[:10], rtol=1e-4) and np.isfinite(s3).all()


def test_length_normalisation():
    rng = np.random.default_rng(1)
    train = _cycles(32, rng, lengths=(60, 61))
    cfg = MVTFlowConfig(epochs=3, milestones="", device="cpu")
    model, prep, _, _ = train_model(train, cfg, 0)
    short = [Cycle(c.signals[:30], 0, 0, 0, 0) for c in train[:8]]
    X, lens = prep.arrays(short)
    assert (lens == 30).all() and prep.L == 60 and (X[:, :, 30:] == 0).all()
    s_len = score(model, X, lens, "cpu", "length")
    s_sum = score(model, X, lens, "cpu", "sum")
    assert np.isfinite(s_len).all() and np.isfinite(s_sum).all()


if __name__ == "__main__":
    import time
    t0 = time.time()
    test_replicate_conv_matches_official()
    test_invertible_and_logdet()
    test_stream_scores_and_strategies()
    test_length_normalisation()
    print(f"ok {time.time() - t0:.1f}s")
