from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from ..data.common import fit_scaler
from .base import Detector, set_seed


def summary_features(cycles, scaler) -> np.ndarray:
    feats = []
    for c in cycles:
        x = scaler.transform(c.signals)
        feats.append(np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0),
                                     np.sqrt((x ** 2).mean(0))]))
    return np.asarray(feats, np.float64)


class IForestDetector(Detector):
    name = "iforest"
    modes = ("finetune",)

    def __init__(self, n_estimators: int = 200, **_ignored):
        self.n_estimators = n_estimators
        self.n_updates = 0

    def _forest(self, seed):
        return IsolationForest(n_estimators=self.n_estimators, random_state=seed, n_jobs=1)

    def fit(self, train, seed: int = 0):
        set_seed(seed)
        self.seed = seed
        self.scaler = fit_scaler(train)
        self.model = self._forest(seed).fit(summary_features(train, self.scaler))
        return self

    def score(self, cycles) -> np.ndarray:
        if len(cycles) == 0:
            return np.zeros(0)
        return -self.model.score_samples(summary_features(cycles, self.scaler))

    def partial_update(self, cycles, mode: str):
        if mode != "finetune":
            raise NotImplementedError(f"iforest does not support {mode!r}")
        if len(cycles) < 8:
            return
        self.n_updates += 1
        self.model = self._forest(self.seed * 100003 + self.n_updates).fit(
            summary_features(cycles, self.scaler))
