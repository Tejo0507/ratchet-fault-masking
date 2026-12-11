from __future__ import annotations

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
