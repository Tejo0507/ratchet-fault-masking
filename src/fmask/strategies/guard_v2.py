from __future__ import annotations

from bisect import bisect_left, bisect_right, insort

import numpy as np

from .guard import GuardStrategy


def trend_e(p, lam):
    return 1.0 + lam * (1.0 - 2.0 * p)


def jump_e(p, kappa):
    return kappa * np.power(max(p, 1e-12), kappa - 1.0)


def conformal_p(bag_sorted, m, u):
    n = len(bag_sorted)
    lo, hi = bisect_left(bag_sorted, m), bisect_right(bag_sorted, m)
    greater, ties = n - hi, hi - lo
    return (greater + u * ties) / n


class EDetector:

    def __init__(self, lams, kappas, c):
        self.lams, self.kappas, self.c = tuple(lams), tuple(kappas), float(c)
        self.R = np.zeros(len(self.lams) + len(self.kappas))

    def update(self, p):
        e = [trend_e(p, l) for l in self.lams] + [jump_e(p, k) for k in self.kappas]
        self.R = (self.R + 1.0) * np.asarray(e)
        stat = float(self.R.mean())
        alarm = stat >= self.c
        if alarm:
            self.R[:] = 0.0
        return stat, alarm


class GuardV2Strategy(GuardStrategy):
    name = "guard_v2"

    def __init__(self, detector_factory, lams=(1.0,), kappas=(), c: float = 1e5,
                 pool: bool = True, bag: str = "fixed", **kw):
        super().__init__(detector_factory, **kw)
        assert bag in ("grow", "fixed")
        self.lams, self.kappas, self.c = tuple(lams), tuple(kappas), float(c)
        self.pool, self.bag = pool, bag
        self.threshold = np.log10(1.0 + self.c)

    def fit(self, train, calib, seed: int = 0):
        super().fit(train, calib, seed)
        self.threshold = np.log10(1.0 + self.c)
        return self

    def pvalues(self, stream):
        segs = self._segments(stream)
        m, hold = self._signal(stream, segs)
        self.m = m
        return self.pvalues_from_signal(m, hold, [c.task_id for c in stream], self.Kb, self.bag)

    @staticmethod
    def pvalues_from_signal(m, hold, tasks, Kb, bag="grow"):
        n = len(m)
        p = np.full(n, np.nan)
        bags: dict = {}
        for t in range(n):
            if hold[t]:
                continue
            b = bags.setdefault(tasks[t], [])
            if len(b) < Kb:
                insort(b, m[t])
                continue
            if bag == "grow":
                insort(b, m[t])
                p[t] = conformal_p(b, m[t], 1.0)
            else:
                b2 = b + [m[t]]
                b2.sort()
                p[t] = conformal_p(b2, m[t], 1.0)
        return p

    @staticmethod
    def edetect(p, tasks, lams, kappas, c, pool=True):
        n = len(p)
        score = np.zeros(n)
        alarm = np.zeros(n, int)
        dets: dict = {}
        last: dict = {}
        for t in range(n):
            key = "pool" if pool else tasks[t]
            if np.isnan(p[t]):
                score[t] = last.get(key, 0.0)
                continue
            d = dets.get(key)
            if d is None:
                d = dets[key] = EDetector(lams, kappas, c)
            stat, a = d.update(float(p[t]))
            score[t] = np.log10(1.0 + stat)
            alarm[t] = int(a)
            last[key] = 0.0 if a else score[t]
        return score, alarm

    def run(self, stream):
        p = self.pvalues(stream)
        self.p = p
        tasks = [c.task_id for c in stream]
        return self.edetect(p, tasks, self.lams, self.kappas, self.c, self.pool)
