"""Slot bookkeeping of the live engine, on the CPU: the real Engine and policy, fake streams and events.

    python tests/test_engine_slots.py        (or pytest tests)
"""
import ctypes
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pape_vllm_ext.expert_cache as X  # noqa: E402
from pape_vllm_ext.host_pool import HostPool  # noqa: E402

N = X.N_EXPERTS
HOLD = [False]      # True: counter copies stay unfinished, so several steps are folded in one tick
HELD = []           # their events
PENDING = []        # the copy batch just issued, waiting for its event
COPIES = []         # (event, batch) in flight, oldest first


class Stream:
    cuda_stream = 1

    def wait_event(self, ev):
        pass


class Event:
    ready = True

    def record(self, stream=None):
        if PENDING:
            self.ready = False
            COPIES.append((self, PENDING.pop()))
        elif HOLD[0]:
            self.ready = False
            HELD.append(self)

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True


def unpinned(fn):
    return lambda *a, pin_memory=False, **k: fn(*a, **k)


def make(slots=1):
    """A one-layer cache whose row j holds the number j, so a wrong mapping is visible."""
    torch.cuda.Stream, torch.cuda.Event = Stream, Event
    if not hasattr(torch, "_slots_test"):
        torch._slots_test = True
        torch.empty, torch.empty_like = unpinned(torch.empty), unpinned(torch.empty_like)
    X.memcpy_batch = lambda dst, src, size, stream: PENDING.append(list(zip(dst, src, size)))
    HOLD[0] = False
    for q in (HELD, PENDING, COPIES):
        q.clear()
    mem = torch.full((N + slots,), -1, dtype=torch.int64)
    mem[:N] = torch.arange(N)
    layer = types.SimpleNamespace(rows={"w": {"va": mem.data_ptr(), "own": N * 8, "row": 8}},
                                  layer=types.SimpleNamespace())
    ec = types.SimpleNamespace(
        layers=[layer], slots=slots, active=slots, rows_total=N + slots, pool=None, trace=None, where={},
        slot_owner=[[None] * slots], phys_all=torch.arange(N).view(1, N, 1).clone(),
        load_all=torch.zeros(1, N + slots, dtype=torch.int32), mem=mem)
    eng = ec.engine = X.Engine(ec, "classlru", 2)
    eng.phys_host = eng.phys_host.clone()       # on the CPU, .cpu() aliases the device map
    eng.on_step(1)                              # the first step only sets the counter baseline
    return ec, eng


def step(ec, *experts):
    """One model step: read each expert through the device map, count it, run the hook."""
    for e in experts:
        row = int(ec.phys_all[0, e, 0])
        assert int(ec.mem[row]) == e, f"expert {e} is mapped to row {row}, which holds {int(ec.mem[row])}"
        ec.load_all[0, row] += 1
    ec.engine.on_step(1)


def one_tick(ec, *steps):
    """Run several steps whose counters all land in the next tick."""
    HOLD[0] = True
    for s in steps:
        step(ec, *s)
    HOLD[0] = False
    for ev in HELD:
        ev.ready = True
    step(ec)


def land():
    """The side stream is FIFO: the oldest copy finishes."""
    ev, batch = COPIES.pop(0)
    for dst, src, size in batch:
        ctypes.memmove(dst, src, size)
    ev.ready = True


def check(eng):
    c = eng.check()
    assert c["ok"], c["examples"]


def test_promoted_and_evicted_in_one_tick():
    ec, eng = make()
    one_tick(ec, [5], [6])                      # 5 is promoted, then evicted for 6
    while COPIES:
        land()
    step(ec)
    check(eng)
    assert int(eng.owner[0, 0]) == 6
    step(ec, 5, 6)


def test_stale_copy_does_not_publish():
    ec, eng = make()
    for e in (5, 6, 5):                         # three copies into slot 0, none finished
        step(ec, e)
    assert len(COPIES) == 3
    while COPIES:
        land()
        step(ec, 5, 6)                          # a step may read between two hooks
        step(ec, 5, 6)
    check(eng)


def test_host_pool_evicted_and_promoted_in_one_tick():
    """Expert 5 has no host copy and no host row is free: its eviction would be blocked."""
    ec, eng = make()
    step(ec, 5)
    land()
    step(ec)
    pool = HostPool(ec, N - 1)
    owner = [e for e in range(N) if e != 5]
    host_of = [-1] * N
    for row, e in enumerate(owner):
        host_of[e] = row
        ec.mem[row] = e
        eng.phys_host[0, e, 0] = row
    pool.host_owner, pool.host_free, pool.small_orig = [owner], [[]], [{}]
    pool.host_of[0] = host_of
    pool.hrow[0].fill_(-1)
    pool.hrow[0, :N - 1] = torch.tensor(owner)
    eng._upload_map()
    pool.active, ec.pool = True, pool
    one_tick(ec, [6], [5])                      # 5 is evicted for 6, then promoted again
    check(eng)
    step(ec, 5, 6)


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            try:
                test()
                print("PASS", name)
            except AssertionError as err:
                failed += 1
                print("FAIL", name, "|", str(err)[:160])
    sys.exit(failed > 0)
