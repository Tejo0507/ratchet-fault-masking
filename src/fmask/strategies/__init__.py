from __future__ import annotations

from .adaptive import AdaBNStrategy, FinetuneStrategy, TAADStrategy
from .base import FrozenStrategy, Strategy
from .conformal import AdaptiveConformalStrategy, ConformalStrategy
from .guard import GUARD_VARIANTS, GuardStrategy, guard_variant
from .guard_v2 import GuardV2Strategy
from .two_level import TwoLevelStrategy

STRATEGIES = {
    "frozen": FrozenStrategy,
    "finetune": FinetuneStrategy,
    "adabn": AdaBNStrategy,
    "taad": TAADStrategy,
    "conformal": ConformalStrategy,
    "conformal_adaptive": AdaptiveConformalStrategy,
    **{n: guard_variant(n) for n in GUARD_VARIANTS},
    "guard_v2": GuardV2Strategy,
    "two_level": TwoLevelStrategy,
}


def make_strategy(name: str, detector_factory, **kw) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; known: {sorted(STRATEGIES)}")
    return STRATEGIES[name](detector_factory, **kw)
