from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
from momentfm import MOMENTPipeline
from momentfm.utils.masking import Masking


class NoNorm(torch.nn.Module):

    def forward(self, x, mode="norm", mask=None):
        return x


def load_model(name: str, revin: bool, device):
    m = MOMENTPipeline.from_pretrained(name, model_kwargs={
        "task_name": "reconstruction", "freeze_embedder": True,
        "freeze_encoder": True, "freeze_head": False})
    m.init()
    if not revin:
        m.normalizer = NoNorm()
    return m.to(device).float().eval()


def fold(x: np.ndarray) -> torch.Tensor:
    n, c, L = x.shape
    return torch.from_numpy(np.ascontiguousarray(x.reshape(n * c, 1, L)))


@torch.no_grad()
def channel_errors(model, x: np.ndarray, device, bs: int) -> np.ndarray:
    model.eval()
    n, c, L = x.shape
    xs = fold(x)
    out = []
    for i in range(0, len(xs), bs):
        b = xs[i:i + bs].to(device)
        ones = torch.ones(b.shape[0], L, device=device)
        rec = model(x_enc=b, input_mask=ones, mask=ones).reconstruction
        out.append(((b - rec) ** 2).mean(dim=(1, 2)).cpu())
    return torch.cat(out).numpy().reshape(n, c)


def aggregate(err_ch: np.ndarray, how: str) -> np.ndarray:
    return err_ch.max(1) if how == "max" else err_ch.mean(1)


def train_head(model, x: np.ndarray, device, epochs: int, lr: float, bs: int,
               mask_ratio: float, gen: torch.Generator):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    masker = Masking(mask_ratio=mask_ratio)
    xs = fold(x)
    L = xs.shape[-1]
    model.eval()
    model.head.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xs), generator=gen)
        for i in range(0, len(xs), bs):
            b = xs[perm[i:i + bs]].to(device)
            ones = torch.ones(b.shape[0], L, device=device)
            mask = masker.generate_mask(x=b, input_mask=ones).to(device).long()
            rec = model(x_enc=b, input_mask=ones, mask=mask).reconstruction
            loss = torch.nn.functional.mse_loss(rec, b)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="AutonLab/MOMENT-1-small")
    p.add_argument("--revin", type=int, default=1)
    p.add_argument("--strategies", nargs="+", default=["frozen"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--agg", default="mean", choices=["mean", "max"])
    p.add_argument("--ft-epochs", type=int, default=3)
    p.add_argument("--ft-lr", type=float, default=1e-4)
    p.add_argument("--mask-ratio", type=float, default=0.3)
    p.add_argument("--update-every", type=int, default=20)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--bs-train", type=int, default=128)
    p.add_argument("--bs-infer", type=int, default=512)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(a.inp)
    train, calib, stream = d["train"], d["calib"], d["stream"]
    model = load_model(a.model, bool(a.revin), dev)
    head0 = copy.deepcopy(model.head.state_dict())
    res: dict[str, np.ndarray] = {}

    def score(x):
        e = channel_errors(model, x, dev, a.bs_infer)
        return aggregate(e, a.agg), e

    def peak_reset():
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    def peak_mb():
        return torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0

    def store(key, cal, st, st_ch, sec, mb):
        res[f"{key}__calib"], res[f"{key}__stream"] = cal, st
        res[f"{key}__stream_ch"] = st_ch.astype(np.float32)
        res[f"{key}__sec"], res[f"{key}__peak_mb"] = np.float64(sec), np.float64(mb)
        print(f"[worker] {key}: {sec:.1f}s for {len(st)} stream cycles, peak {mb:.0f} MB", flush=True)

    if "frozen" in a.strategies:
        model.head.load_state_dict(head0)
        cal, _ = score(calib)
        peak_reset(); t = time.perf_counter()
        st, st_ch = score(stream)
        sec = time.perf_counter() - t
        for s in a.seeds:
            store(f"frozen__seed{s}", cal, st, st_ch, sec, peak_mb())

    for s in a.seeds:
        if not {"finetune_head", "finetune_online"} & set(a.strategies):
            break
        torch.manual_seed(s); np.random.seed(s)
        gen = torch.Generator().manual_seed(s)
        model.head.load_state_dict(head0)
        peak_reset(); t = time.perf_counter()
        train_head(model, train, dev, a.ft_epochs, a.ft_lr, a.bs_train, a.mask_ratio, gen)
        print(f"[worker] seed{s}: head fine-tune on {len(train)} train cycles "
              f"{time.perf_counter() - t:.1f}s, peak {peak_mb():.0f} MB", flush=True)
        head_ft = copy.deepcopy(model.head.state_dict())
        cal, _ = score(calib)
        if "finetune_head" in a.strategies:
            peak_reset(); t = time.perf_counter()
            st, st_ch = score(stream)
            store(f"finetune_head__seed{s}", cal, st, st_ch, time.perf_counter() - t, peak_mb())
        if "finetune_online" in a.strategies:
            model.head.load_state_dict(head_ft)
            n = len(stream)
            st, st_ch = np.empty(n), np.empty((n, stream.shape[1]))
            peak_reset(); t = time.perf_counter()
            i = 0
            while i < n:
                j = min(n, i + a.update_every)
                st[i:j], st_ch[i:j] = score(stream[i:j])
                if j < n:
                    train_head(model, stream[max(0, j - a.window):j], dev, a.ft_epochs,
                               a.ft_lr, a.bs_train, a.mask_ratio, gen)
                i = j
            store(f"finetune_online__seed{s}", cal, st, st_ch, time.perf_counter() - t, peak_mb())

    res["config"] = np.array(json.dumps(vars(a)))
    np.savez(a.out, **res)


if __name__ == "__main__":
    main()
