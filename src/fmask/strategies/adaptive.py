from __future__ import annotations

import numpy as np

from .base import Strategy


class FinetuneStrategy(Strategy):
    name = "finetune"
    update_mode = "finetune"

    def __init__(self, detector_factory, update_every: int = 20, window: int = 100, **kw):
        super().__init__(detector_factory, update_every=update_every, window=window, **kw)


class AdaBNStrategy(Strategy):
    name = "adabn"
    update_mode = "adabn"

    def __init__(self, detector_factory, update_every: int = 10, window: int = 50, **kw):
        super().__init__(detector_factory, update_every=update_every, window=window, **kw)


class TAADStrategy(AdaBNStrategy):
    name = "taad"
    update_mode = "taad"
    needs_adapter = True


class _RecalMixin:

    def fit(self, train, calib, seed: int = 0):
        super().fit(train, calib, seed)
        self.calib = list(calib)
        self.thresholds = []
        return self

    def _recalibrate(self):
        self.calib_scores = self.det.score(self.calib)
        self.threshold = float(np.percentile(self.calib_scores, 100 * (1 - self.alpha)))

    def run(self, stream):
        n = len(stream)
        scores = np.empty(n)
        alarms = np.zeros(n, int)
        i = 0
        while i < n:
            j = min(n, i + self.update_every)
            scores[i:j] = self.det.score(stream[i:j])
            alarms[i:j] = scores[i:j] > self.threshold
            self.thresholds.append(self.threshold)
            if j < n:
                self.det.partial_update(stream[max(0, j - self.window):j], self.update_mode)
                self._recalibrate()
            i = j
        return scores, alarms


class FinetuneRecalStrategy(_RecalMixin, FinetuneStrategy):
    name = "finetune_recal"


class AdaBNRecalStrategy(_RecalMixin, AdaBNStrategy):
    name = "adabn_recal"
