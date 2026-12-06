"""Host pool (#5): in cache mode, host RAM holds only the experts the bank doesn't.

Off by default. With PAPE_EXPERT_CACHE_HOST_ROWS = H < 256, each layer's host rows become a pool
of H slots once the engine has filled the bank:
  * an uncached expert lives in a host slot j (< H); the map points at row j, not at row e;
  * a promoted expert keeps its host copy while the pool has spare rows (hybrid), and drops it
    when free rows run short (exclusive), so evicting it then needs a D2H copy back into a free
    host slot, issued on its own stream and published when done (the bank slot is reused only
    after that, like promotions);
  * host memory is H rows per tensor kind (page-rounded) instead of 256.

Supported: experts created in host rows at load (small GPUs, #9: rows without an allocator
alias). The production lease path (aliased rows, 13 layers whose w2 scales share a segment with
the shared expert) is not, yet: activation refuses there.
"""
from __future__ import annotations

import logging
import time

import torch

log = logging.getLogger("pape.expert_cache")
N_EXPERTS = 256


class HostPool:
    def __init__(self, ec, rows: int, reserve: int = 6):
        from pape_vllm_ext.expert_cache import SMALL
        self.ec = ec
        self.rows = rows                  # H: host rows per layer
        self.reserve = reserve            # free rows kept (copies in flight need them)
        self.active = False
        L = len(ec.layers)
        self.host_of = [[e for e in range(N_EXPERTS)] for _ in range(L)]   # expert -> host row (-1 none)
        self.host_owner: list[list[int]] = []
        self.host_free: list[list[int]] = []
        self.unsafe: dict[tuple[int, int], torch.cuda.Event] = {}   # freed rows queued steps may still read
        self.pending_free: list[tuple[int, int]] = []               # freed this hook, event set after upload
        self.allocs: list[dict] = []      # per layer: kind -> (handle, mapped bytes)
        self.small_orig: list[dict] = []  # per layer: kind -> [256, ...] original per-expert values
        self.small_kinds = SMALL
        # host row -> expert as a tensor, snapshotted by the engine each step to fold the per-row
        # counters back to experts (the counters count physical rows)
        self.hrow = torch.arange(N_EXPERTS, dtype=torch.int64).repeat(L, 1)
        self.stats = {"evict_copies": 0, "evict_free": 0, "evict_blocked": 0, "dropped": 0, "revived": 0}

    # ---- geometry --------------------------------------------------------------------------
    def _small(self, lc):
        for kind in self.small_kinds:
            t = getattr(lc.layer, kind, None)
            if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == self.ec.rows_total:
                yield kind, t

    def bytes(self) -> int:
        if not self.active:
            return 0
        return sum(n for a in self.allocs for _, n in a.values())

    def supported(self) -> str | None:
        ec = self.ec
        be = getattr(ec, "backend", None)
        if be is not None and getattr(be, "name", "nvfp4") != "nvfp4":
            return f"host pool is only validated on the NVFP4 backend (this is {be.name})"
        if ec.rows_where != "host":
            return "experts not in host rows"
        for lc in ec.layers:
            for r in lc.rows.values():
                if r.get("alias"):
                    return "aliased rows (production lease path) not supported yet"
        if ec.engine is None:
            return "needs the engine (cache mode)"
        return None

    # ---- activation: 256 identity rows -> H pool rows ----------------------------------------
    def activate(self) -> dict:
        """Compact every layer's host rows into H rows: uncached experts first, then bank
        residents (they keep a host copy while there's room). Runs between steps; synchronises."""
        from pape_vllm_ext.expert_cache import _drv, _round, create_host, memcpy_batch
        why = self.supported()
        if why:
            return {"refused": True, "why": why}
        ec, eng = self.ec, self.ec.engine
        t0 = time.time()
        drv = _drv()
        torch.cuda.synchronize()
        eng._publish_all()
        H, gran = self.rows, ec.gran
        side = torch.cuda.Stream()
        self.host_owner, self.host_free, self.allocs, self.small_orig = [], [], [], []
        for l, lc in enumerate(ec.layers):
            ph = eng.phys_host[l, :, 0].tolist()
            uncached = [e for e in range(N_EXPERTS) if ph[e] < N_EXPERTS]
            cached = sorted((e for e in range(N_EXPERTS) if ph[e] >= N_EXPERTS),
                            key=lambda e: -float(eng.pol.crf[l, e]))
            Hl = min(N_EXPERTS, max(H, len(uncached) + self.reserve))   # a layer whose bank isn't full gets a few more
            keep = uncached + cached[:max(0, Hl - self.reserve - len(uncached))]
            owner = keep + [-1] * (Hl - len(keep))
            # big rows: new compact allocation, copy, swap the mapping
            al = {}
            for kind, r in lc.rows.items():
                size = _round(Hl * r["row"], gran)
                new = create_host(size)
                tmp = drv.reserve(size)
                drv.map(tmp, size, new)
                drv.set_access(tmp, size, ec.dev)
                dsts = [tmp + j * r["row"] for j in range(len(keep))]
                srcs = [r["va"] + e * r["row"] for e in keep]
                memcpy_batch(dsts, srcs, [r["row"]] * len(keep), side.cuda_stream)
                side.synchronize()
                drv.unmap(tmp, size)
                drv.free_reserved(tmp, size)
                drv.unmap(r["va"], r["own"])
                drv.release(r["handle"])
                drv.map(r["va"], size, new)
                for off in range(size, r["own"], gran):          # rows >= H: never referenced
                    drv.map(r["va"] + off, gran, ec.dummy)
                drv.set_access(r["va"], r["own"], ec.dev)
                r["handle"] = None
                al[kind] = (new, size)
            # per-expert scales follow the rows
            so = {}
            idx = torch.tensor(keep, dtype=torch.int64, device="cuda")
            for kind, t in self._small(lc):
                so[kind] = t.data[:N_EXPERTS].clone()
                t.data[:len(keep)].copy_(so[kind].index_select(0, idx))
            self.small_orig.append(so)
            self.allocs.append(al)
            self.host_owner.append(owner)
            self.host_free.append([j for j in range(len(keep), Hl)])
            hof = [-1] * N_EXPERTS
            for j, e in enumerate(keep):
                hof[e] = j
            self.host_of[l] = hof
            self.hrow[l].fill_(-1)
            self.hrow[l, :len(owner)] = torch.tensor(owner, dtype=torch.int64)
            for e in uncached:
                eng.phys_host[l, e, 0] = hof[e]
        eng._upload_map()
        torch.cuda.synchronize()
        self.active = True
        out = {"rows": H, "rows_max": max(len(o) for o in self.host_owner), "host_gib": round(self.bytes() / 2**30, 2),
               "s": round(time.time() - t0, 2)}
        log.warning("expert cache: host pool active: %s", out)
        return out

    def deactivate(self) -> dict:
        """Back to 256 identity host rows (every expert gets its own row again). Synchronises."""
        from pape_vllm_ext.expert_cache import _drv, create_host, memcpy_batch
        if not self.active:
            return {"active": False}
        ec, eng = self.ec, self.ec.engine
        t0 = time.time()
        drv = _drv()
        torch.cuda.synchronize()
        if eng is not None:
            eng._publish_all()
            self.poll(block=True)
        side = torch.cuda.Stream()
        for l, lc in enumerate(ec.layers):
            hof = self.host_of[l]
            for kind, r in lc.rows.items():
                new = create_host(r["own"])
                tmp = drv.reserve(r["own"])
                drv.map(tmp, r["own"], new)
                drv.set_access(tmp, r["own"], ec.dev)
                dsts, srcs = [], []
                for e in range(N_EXPERTS):
                    if hof[e] >= 0:
                        src = r["va"] + hof[e] * r["row"]
                    else:                                   # only in the bank
                        slot = eng.slot_of[l][e]
                        src = r["va"] + r["own"] + slot * r["row"]
                    dsts.append(tmp + e * r["row"]); srcs.append(src)
                memcpy_batch(dsts, srcs, [r["row"]] * N_EXPERTS, side.cuda_stream)
                side.synchronize()
                drv.unmap(tmp, r["own"])
                drv.free_reserved(tmp, r["own"])
                h, size = self.allocs[l][kind]
                drv.unmap(r["va"], size)
                for off in range(size, r["own"], ec.gran):
                    drv.unmap(r["va"] + off, ec.gran)
                drv.release(h)
                drv.map(r["va"], r["own"], new)
                drv.set_access(r["va"], r["own"], ec.dev)
                r["handle"] = new
            for kind, t in self._small(lc):
                t.data[:N_EXPERTS].copy_(self.small_orig[l][kind])
            if eng is not None:
                for e in range(N_EXPERTS):
                    if int(eng.phys_host[l, e, 0]) < N_EXPERTS:
                        eng.phys_host[l, e, 0] = e
            self.host_of[l] = list(range(N_EXPERTS))
            self.hrow[l] = torch.arange(N_EXPERTS, dtype=torch.int64)
        if eng is not None:
            eng._upload_map()
        torch.cuda.synchronize()
        self.active = False
        self.allocs, self.host_owner, self.host_free, self.small_orig = [], [], [], []
        self.unsafe.clear(); self.pending_free = []
        return {"active": False, "s": round(time.time() - t0, 2)}

    # ---- per-step pieces (called by the engine) -----------------------------------------------
    def row(self, l: int, e: int) -> int:
        return self.host_of[l][e] if self.active else e

    def take(self, l: int) -> int | None:
        fr = self.host_free[l]
        for i, j in enumerate(fr):
            ev = self.unsafe.get((l, j))
            if ev is None or ev.query():
                self.unsafe.pop((l, j), None)
                return fr.pop(i)
        return None

    def after_publish(self, l: int, e: int) -> None:
        """A promotion went live: drop its host copy if free rows run short (exclusive)."""
        if not self.active or len(self.host_free[l]) >= self.reserve:
            return
        j = self.host_of[l][e]
        if j < 0:
            return
        self.host_of[l][e] = -1
        self.host_owner[l][j] = -1
        self.hrow[l, j] = -1
        self.pending_free.append((l, j))       # queued steps may still read it: free after the upload
        self.stats["dropped"] += 1

    def uploaded(self, ev: torch.cuda.Event) -> None:
        for l, j in self.pending_free:
            self.host_free[l].append(j)
            self.unsafe[(l, j)] = ev
        self.pending_free = []

    def evict_copy(self, eng, items: list[tuple[int, int, int]]) -> list[tuple[int, int, int, int]]:
        """Issue D2H copies bank slot -> free host row for evicted experts without a host copy.
        Returns the (l, e, slot, row) started; the rest are blocked (no free row)."""
        from pape_vllm_ext.expert_cache import memcpy_batch
        started = []
        dsts, srcs, sizes = [], [], []
        for l, e, slot in items:
            j = self.take(l)
            if j is None:
                self.stats["evict_blocked"] += 1
                continue
            self.host_owner[l][j] = e
            self.hrow[l, j] = e
            for own, bank, rb in eng.geo_big[l]:
                dsts.append(own + j * rb); srcs.append(bank + slot * rb); sizes.append(rb)
            for kind, rb in eng.geo_small[l]:
                orig = self.small_orig[l][kind]
                t = getattr(self.ec.layers[l].layer, kind)
                dsts.append(t.data_ptr() + j * rb); srcs.append(orig.data_ptr() + e * rb); sizes.append(rb)
            started.append((l, e, slot, j))
        if started:
            memcpy_batch(dsts, srcs, sizes, eng.d2h.cuda_stream)
            ev = torch.cuda.Event()
            ev.record(eng.d2h)
            eng.leaving.append((ev, started))
            self.stats["evict_copies"] += len(started)
        return started

    def evict_sync(self, eng, l: int, e: int, slot: int) -> bool:
        """Synchronous variant for live resize (#4): copy now, point the map at the host row."""
        from pape_vllm_ext.expert_cache import memcpy_batch
        if self.host_of[l][e] >= 0:
            return True
        j = self.take(l)
        if j is None:
            return False
        dsts, srcs, sizes = [], [], []
        for own, bank, rb in eng.geo_big[l]:
            dsts.append(own + j * rb); srcs.append(bank + slot * rb); sizes.append(rb)
        for kind, rb in eng.geo_small[l]:
            t = getattr(self.ec.layers[l].layer, kind)
            dsts.append(t.data_ptr() + j * rb); srcs.append(self.small_orig[l][kind].data_ptr() + e * rb); sizes.append(rb)
        memcpy_batch(dsts, srcs, sizes, eng.d2h.cuda_stream)
        eng.d2h.synchronize()
        self.host_of[l][e] = j
        self.host_owner[l][j] = e
        self.hrow[l, j] = e
        return True

    def poll(self, block: bool = False) -> None:
        pass   # D2H completion is handled by Engine._publish (leaving list)

    def check(self, eng) -> list:
        bad = []
        if not self.active:
            return bad
        for l in range(len(self.ec.layers)):
            hof, own = self.host_of[l], self.host_owner[l]
            leaving = {e for _, items in eng.leaving for (ll, e, _s, _j) in items if ll == l}
            for e in range(N_EXPERTS):
                ph = int(eng.phys_host[l, e, 0])
                if ph < N_EXPERTS and (hof[e] != ph or own[ph] != e):
                    bad.append(("map points at a host row the expert doesn't own", l, e, ph))
                if hof[e] < 0 and eng.slot_of[l][e] < 0:
                    bad.append(("expert has no copy", l, e))
                if hof[e] >= 0 and own[hof[e]] != e:
                    bad.append(("host_of / host_owner disagree", l, e))
            for j, e in enumerate(own):
                if e >= 0 and hof[e] != j and e not in leaving:
                    bad.append(("host row owned by an expert that points elsewhere", l, j, e))
            fr = self.host_free[l]
            if len(set(fr)) != len(fr) or any(own[j] >= 0 for j in fr):
                bad.append(("bad host free list", l))
        return bad

    def status(self) -> dict:
        if not self.active:
            return {"active": False, "target_rows": self.rows}
        used = sum(sum(1 for e in o if e >= 0) for o in self.host_owner)
        return {"active": True, "rows": self.rows, "host_gib": round(self.bytes() / 2**30, 2),
                "rows_used_avg": round(used / max(1, len(self.host_owner)), 1),
                "free_avg": round(sum(len(f) for f in self.host_free) / max(1, len(self.host_free)), 1), **self.stats}
