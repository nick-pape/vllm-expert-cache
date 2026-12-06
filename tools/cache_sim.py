"""Offline expert-cache simulator for a routing trace from pape_vllm_ext (ec_trace).

Replays per-step routing (which experts each MoE layer used, per engine step) through cache
policies with the mechanics of our vLLM cache:
  * a miss in step t is read zero-copy from host during step t;
  * promotions happen BETWEEN steps (after t, visible from t+1), at most `budget` per step
    (each is a 1.69 MiB host->GPU copy, ~65 us at 26.7 GB/s);
  * steps with more than `prefill_tok` tokens can be kept out of the policy (no promotions, no
    recency/frequency updates), like upstream llama.cpp.
Per-layer banks of `slots` experts (the FlashInfer workspace rules out one shared bank).

Usage: python3 cache_sim.py trace.pkl [--slots 32,64,96] [--budget 64]
"""
from __future__ import annotations

import argparse
import math
import pickle
import os
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pape_vllm_ext.cache_policy import LRU, SLRU, ClassLRU, LFUDecay, Static  # noqa: E402


def belady_hits(seq, slots):
    """Belady (MIN) on per-step expert sets with unlimited promotions between steps: an upper bound.
    Keeps the `slots` experts whose next use is soonest."""
    import bisect
    pos: dict[int, list[int]] = {}
    for i, used in enumerate(seq):
        for e in used:
            pos.setdefault(e, []).append(i)

    def nxt(e, i):
        p = pos.get(e, [])
        j = bisect.bisect_right(p, i)
        return p[j] if j < len(p) else math.inf

    res: set[int] = set()
    hits = uses = 0
    for i, used in enumerate(seq):
        u = set(used)
        hits += len(u & res)
        uses += len(u)
        pool = res | u
        if len(pool) > slots:
            res = set(sorted(pool, key=lambda e: nxt(e, i))[:slots])
        else:
            res = pool
    return hits, uses


def run(trace, slots_list, budget, prefill_tok, lag=1, only=None, host_rows=256, evict_lag=1, reserve=None):
    steps = trace["steps"]
    L = trace["layers"]
    decode = [s for s in steps if s[0] <= prefill_tok]
    print(f"trace: {len(steps)} steps ({len(decode)} decode <= {prefill_tok} tokens), {L} layers")
    uniq = sum(len(s[1][l]) for s in decode for l in range(L)) / max(1, len(decode) * L)
    print(f"mean unique experts per layer per decode step: {uniq:.1f}")
    totals = [[0] * 256 for _ in range(L)]
    for s in steps:
        for l in range(L):
            for e, c in zip(s[1][l], s[2][l]):
                totals[l][int(e)] += int(c)
    print(f"\n{'policy':<22}" + "".join(f"{'slots ' + str(n):>26}" for n in slots_list))
    print(f"{'':<22}" + "".join(f"{'hit%':>9}{'miss/st':>9}{'promo/st':>8}" for _ in slots_list))
    makers = [
        ("lru", lambda n, l: LRU(n)),
        ("slru", lambda n, l: SLRU(n)),
        ("classlru-h64", lambda n, l: ClassLRU(n, 64)),
        ("classlru-h256", lambda n, l: ClassLRU(n, 256)),
        ("classlru-h64-admit", lambda n, l: ClassLRU(n, 64, admit=True)),
        ("lfu-decay-h256", lambda n, l: LFUDecay(n, 256)),
        ("lfu-decay-h1024", lambda n, l: LFUDecay(n, 1024)),
        ("static-oracle", lambda n, l: Static(n, totals[l])),
    ]
    if only:
        makers = [m for m in makers if m[0] in only]
    print(f"lag {lag}: a promotion decided after step t is first usable at step t+{lag} (evictions immediate)")
    if host_rows < 256:
        print(f"host rows {host_rows}/layer: an evicted expert without a host copy is copied back (D2H); the promotion "
              f"taking its slot is usable {evict_lag} step(s) later than usual")
    for name, mk in makers:
        row = f"{name:<22}"
        for n in slots_list:
            pols = [mk(n, l) for l in range(L)]
            hist = [[] for _ in range(L)]          # resident sets after earlier steps (for lag > 1)
            hits = uses = misses_dec = promos = 0
            # host pool (#5): experts with a host copy; at boot all 256 are on host (the boot peak)
            hc = [set(range(256)) for _ in range(L)]
            delayed = [dict() for _ in range(L)]   # expert -> first step it is usable (slot freed by a D2H copy)
            res_floor = reserve if reserve is not None else budget
            d2h = over = 0
            for t, (ntok, used, cnt) in enumerate(steps):
                is_dec = ntok <= prefill_tok
                for l in range(L):
                    u = [int(e) for e in used[l]]
                    vis = pols[l].res
                    if host_rows < 256 and delayed[l]:
                        vis = {e for e in vis if delayed[l].get(e, 0) <= t}
                    if lag > 1:
                        # res after step t-1 already holds what step t-1 decided (usable at t
                        # with lag 1); with lag N only decisions up to step t-N count
                        old = hist[l][-lag] if len(hist[l]) >= lag else set()
                        vis = vis & old            # promoted too recently = not yet usable
                    h = sum(1 for e in u if e in vis)
                    if is_dec:
                        hits += h
                        uses += len(u)
                        misses_dec += len(u) - h
                    before = set(pols[l].res) if host_rows < 256 else None
                    promos += pols[l].step(u, cnt[l], t, learn=is_dec, budget=budget)
                    if host_rows < 256:
                        after = pols[l].res
                        ev, pr = before - after, after - before
                        slow = 0
                        for e in ev:                       # every expert keeps one copy
                            if e not in hc[l]:
                                hc[l].add(e); d2h += 1; slow += 1
                        for i, e in enumerate(sorted(pr)):
                            if i < slow:                    # its slot frees only after the D2H copy
                                delayed[l][e] = t + 1 + evict_lag
                        free = host_rows - len(hc[l])
                        for e in sorted(after - set(delayed[l])):
                            if free >= res_floor:
                                break
                            if e in hc[l]:                  # drop host copies of bank residents
                                hc[l].discard(e); free += 1
                        if free < 0:
                            over += 1
                        for e in [x for x, s_ in delayed[l].items() if s_ <= t]:
                            del delayed[l][e]
                    if lag > 1:
                        hist[l].append(set(pols[l].res))
                        del hist[l][:-lag]
            row += f"{100 * hits / max(uses, 1):>9.1f}{misses_dec / max(len(decode), 1):>9.1f}{promos / max(len(steps), 1):>8.1f}"
            if host_rows < 256:
                row += f" d2h/st {d2h / max(len(steps), 1):.1f} over {100 * over / max(len(steps) * L, 1):.0f}%"
        print(row, flush=True)
    row = f"{'belady (upper bound)':<22}"
    for n in slots_list:
        h = u = 0
        for l in range(L):
            seq = [[int(e) for e in s[1][l]] for s in decode]
            a, b = belady_hits(seq, n)
            h += a
            u += b
        row += f"{100 * h / max(u, 1):>9.1f}{(u - h) / max(len(decode), 1):>9.1f}{'':>8}"
    print(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--slots", default="32,64,96")
    ap.add_argument("--budget", type=int, default=64, help="promotions per layer per step")
    ap.add_argument("--prefill-tok", type=int, default=64)
    ap.add_argument("--lag", type=int, default=1, help="steps until a promotion is usable (live engine: ~3-4)")
    ap.add_argument("--policies", default="", help="comma list, e.g. classlru-h64,lru (default: all)")
    ap.add_argument("--host-rows", type=int, default=256, help="#5: host expert rows per layer (256 = all experts on host)")
    ap.add_argument("--evict-lag", type=int, default=1, help="#5: steps a D2H eviction copy delays the slot's next promotion")
    ap.add_argument("--reserve", type=int, default=None, help="#5: free host rows kept (default: budget)")
    a = ap.parse_args()
    run(pickle.load(open(a.trace, "rb")), [int(x) for x in a.slots.split(",")], a.budget, a.prefill_tok, a.lag,
        [x for x in a.policies.split(",") if x], a.host_rows, a.evict_lag, a.reserve)
