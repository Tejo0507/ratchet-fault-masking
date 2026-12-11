from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_device():
    import torch
    dev = os.environ.get("FMASK_DEVICE")
    if dev:
        return torch.device(dev)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Detector:
    name = "base"
    modes: tuple[str, ...] = ()

    def fit(self, train, seed: int = 0):
        raise NotImplementedError

    def score(self, cycles) -> np.ndarray:
        raise NotImplementedError

    def supports(self, mode: str) -> bool:
        return mode in self.modes

    def partial_update(self, cycles, mode: str):
        raise NotImplementedError(f"{self.name} does not support partial_update(mode={mode!r})")
