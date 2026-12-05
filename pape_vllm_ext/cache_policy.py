"""Expert-cache replacement policies, shared by the live cache (expert_cache.py) and the offline
simulator (../tools/cache_sim.py). One instance per MoE layer; `res` is the set of resident experts.
`step(used, counts, t, learn, budget)` runs between engine steps: update state from the experts the
last step used, then promote at most `budget` misses (evicting as needed). It returns the list of
(promoted, evicted-or-None) pairs; the caller does the copies and map updates."""
from __future__ import annotations

import math
from collections import OrderedDict


class Policy:
    name = "?"

    def __init__(self, slots: int):
        self.slots = slots
        self.res: set[int] = set()

    def step(self, used, counts, t: int, learn: bool, budget: int) -> int:
        """Update after a step that used `used`; return promotions made (<= budget)."""
        raise NotImplementedError

    def advance(self, used, counts, t: int, learn: bool, budget: int) -> tuple[list[int], list[int]]:
        """step() for the live cache: (experts to promote, experts to evict)."""
        before = set(self.res)
        self.step(used, counts, t, learn, budget)
        return sorted(self.res - before), sorted(before - self.res)


class LRU(Policy):
    name = "lru"

    def __init__(self, slots):
        super().__init__(slots)
        self.od: OrderedDict[int, None] = OrderedDict()

    def step(self, used, counts, t, learn, budget):
        if not learn:
            return 0
        for e in used:
            if e in self.od:
                self.od.move_to_end(e)
        p = 0
        for e in used:
            if e in self.res or p >= budget:
                continue
            if len(self.res) >= self.slots:
                victim = next((v for v in self.od if v not in used), None)
                if victim is None:
                    break
                del self.od[victim]
                self.res.discard(victim)
            self.res.add(e)
            self.od[e] = None
            p += 1
        return p


class SLRU(Policy):
    """Probation + protected (50/50, upstream #30637): a hit in probation promotes to protected."""
    name = "slru"

    def __init__(self, slots):
        super().__init__(slots)
        self.prot_cap = slots // 2
        self.prob: OrderedDict[int, None] = OrderedDict()
        self.prot: OrderedDict[int, None] = OrderedDict()

    def step(self, used, counts, t, learn, budget):
        if not learn:
            return 0
        for e in used:
            if e in self.prot:
                self.prot.move_to_end(e)
            elif e in self.prob:
                del self.prob[e]
                self.prot[e] = None
                if len(self.prot) > self.prot_cap:
                    d, _ = self.prot.popitem(last=False)
                    self.prob[d] = None
                    self.prob.move_to_end(d, last=False)
        p = 0
        for e in used:
            if e in self.res or p >= budget:
                continue
            if len(self.res) >= self.slots:
                victim = next((v for v in self.prob if v not in used), None) or next((v for v in self.prot if v not in used), None)
                if victim is None:
                    break
                self.prob.pop(victim, None)
                self.prot.pop(victim, None)
                self.res.discard(victim)
            self.res.add(e)
            self.prob[e] = None
            p += 1
        return p


class ClassLRU(Policy):
    """Upstream llama.cpp #31233: decayed use count (CRF, half-life in steps) kept across evictions;
    victim = the resident with the largest age / 2^class. `admit` = only promote a miss whose CRF
    beats the victim's (admission control, the cpu_share idea)."""

    def __init__(self, slots, half_life=64.0, admit=False):
        super().__init__(slots)
        self.h = half_life
        self.admit = admit
        self.name = f"classlru-h{int(half_life)}" + ("-admit" if admit else "")
        self.crf: dict[int, float] = {}
        self.crf_t: dict[int, int] = {}
        self.last: dict[int, int] = {}

    def _crf(self, e, t):
        c = self.crf.get(e, 0.0)
        return c * 0.5 ** ((t - self.crf_t.get(e, t)) / self.h) if c else 0.0

    def step(self, used, counts, t, learn, budget):
        if not learn:
            return 0
        for e, c in zip(used, counts):
            self.crf[e] = self._crf(e, t) + 1.0
            self.crf_t[e] = t
            self.last[e] = t
        p = 0
        for e in sorted((e for e in used if e not in self.res), key=lambda e: -self._crf(e, t)):
            if p >= budget:
                break
            if len(self.res) >= self.slots:
                cands = [v for v in self.res if v not in used]
                if not cands:
                    break
                victim = max(cands, key=lambda v: (t - self.last.get(v, 0)) / 2 ** max(0, int(math.log2(max(self._crf(v, t), 1e-9)) + 1)))
                if self.admit and self._crf(victim, t) >= self._crf(e, t):
                    continue
                self.res.discard(victim)
            self.res.add(e)
            p += 1
        return p


class LFUDecay(Policy):
    """Keep the top-`slots` experts by decayed count; re-rank every step, swap at most `budget`."""

    def __init__(self, slots, half_life=256.0):
        super().__init__(slots)
        self.h = half_life
        self.name = f"lfu-decay-h{int(half_life)}"
        self.score = [0.0] * 256

    def step(self, used, counts, t, learn, budget):
        if not learn:
            return 0
        f = 0.5 ** (1 / self.h)
        self.score = [s * f for s in self.score]
        for e, c in zip(used, counts):
            self.score[e] += 1.0
        want = set(sorted(range(256), key=lambda e: -self.score[e])[: self.slots])
        ins = [e for e in sorted(want - self.res, key=lambda e: -self.score[e])]
        outs = sorted(self.res - want, key=lambda e: self.score[e])
        p = 0
        for e in ins:
            if p >= budget:
                break
            if len(self.res) >= self.slots:
                if not outs:
                    break
                self.res.discard(outs.pop(0))
            self.res.add(e)
            p += 1
        return p


class Static(Policy):
    """Top-`slots` by total use over the whole trace (an oracle-ish static placement)."""
    name = "static-oracle"

    def __init__(self, slots, totals):
        super().__init__(slots)
        self.res = set(sorted(range(256), key=lambda e: -totals[e])[:slots])

    def step(self, used, counts, t, learn, budget):
        return 0


