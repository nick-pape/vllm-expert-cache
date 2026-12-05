"""Fixed-size MoE expert cache for Qwen4 in vLLM (#208 v2).

Layout (built once after the model loads, before CUDA graph capture):
  for every MoE layer and every per-expert tensor, one reserved virtual range of 256 + B rows:
    rows [0, 256)      the layer's own experts: GPU memory normally, pinned host memory in cache
                       mode (the master copy; misses read it zero-copy over PCIe)
    rows [256, 256+B)  the layer's own bank of B slots; backed by one shared dummy page until the
                       cache is enabled. (A bank shared by all layers was tried first: FlashInfer's
                       workspace grows with the expert count, ~887 MB per buffer at 3,896 rows.)
  small per-expert tensors (alphas, input scales) are plain GPU tensors with 256 + B rows.
A per-layer map phys[e] (= e, or 256 + slot when cached) is applied inside the captured graph by
vLLM's EPLB mapping kernel, which also counts how often each physical row is used. The host only
ever changes tensor contents between steps, so CUDA graphs stay valid.

Enabled by PAPE_EXPERT_CACHE_SLOTS=B (the vLLM general plugin in plugin.py patches the worker's
load_model). Methods for vLLM's /collective_rpc are in ExpertCacheExtension.
"""
from __future__ import annotations

import logging
import math
import os
import time

import torch

log = logging.getLogger("pape.expert_cache")

N_EXPERTS = 256
BIG = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")   # VMM-backed rows
SMALL = ("w13_weight_scale_2", "w2_weight_scale_2", "w13_input_scale", "w2_input_scale")


def _drv():
    from vllm.utils.vmm_driver import get_vmm_driver
    return get_vmm_driver()


def _cu():
    from cuda.bindings import driver
    return driver


def _check(res):
    err = res[0] if isinstance(res, tuple) else res
    if err != _cu().CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None


def create_host(size: int) -> int:
    cu = _cu()
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = 0
    return int(_check(cu.cuMemCreate(size, prop, 0)))


def memcpy(dst: int, src: int, size: int, stream: int = 0) -> None:
    cu = _cu()
    _check(cu.cuMemcpyAsync(cu.CUdeviceptr(dst), cu.CUdeviceptr(src), size, cu.CUstream(stream)))


class _Ptr:
    """Lets torch.as_tensor wrap raw device memory without copying."""

    def __init__(self, ptr: int, shape: tuple[int, ...]):
        self.__cuda_array_interface__ = {"shape": shape, "typestr": "|u1", "data": (ptr, False), "version": 3,
                                         "strides": None}


def tensor_at(ptr: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    raw = torch.as_tensor(_Ptr(ptr, (nbytes,)), device="cuda")
    return raw.view(dtype).view(shape)


def _round(n: int, g: int) -> int:
    return (n + g - 1) // g * g


class Bank:
    """One physical bank per tensor kind, mapped at every layer's [256, 256+B) rows."""

    def __init__(self, slots: int, gran: int):
        self.slots, self.gran = slots, gran
        self.kinds: dict[str, dict] = {}     # kind -> {row, size, handle, vas: [va]}
        self.mapped = False
        self.dummy = None                    # one 2 MiB page backing every bank address while off

    def add(self, kind: str, row: int, va: int) -> None:
        k = self.kinds.setdefault(kind, {"row": row, "size": _round(self.slots * row, self.gran), "handle": None,
                                         "vas": []})
        assert k["row"] == row, (kind, k["row"], row)
        k["vas"].append(va)

    def bytes(self) -> int:
        return sum(k["size"] for k in self.kinds.values())

    def _pages(self):
        for k in self.kinds.values():
            for va in k["vas"]:
                for off in range(0, k["size"], self.gran):
                    yield va + off

    def map_dummy(self, dev: int) -> None:
        """Back every bank address with one shared page: kernels (e.g. FlashInfer's autotuner, which
        routes to random expert rows) must never touch unmapped memory."""
        drv = _drv()
        if self.dummy is None:
            self.dummy = drv.create(self.gran, dev)
        for p in self._pages():
            drv.map(p, self.gran, self.dummy)
        for k in self.kinds.values():
            for va in k["vas"]:
                drv.set_access(va, k["size"], dev)

    def unmap_dummy(self) -> None:
        drv = _drv()
        for p in self._pages():
            drv.unmap(p, self.gran)

    def map(self, dev: int) -> None:
        if self.mapped:
            return
        drv = _drv()
        torch.cuda.synchronize()
        self.unmap_dummy()
        for k in self.kinds.values():
            k["handle"] = drv.create(k["size"], dev)
            for va in k["vas"]:
                drv.map(va, k["size"], k["handle"])
                drv.set_access(va, k["size"], dev)
        self.mapped = True

    def unmap(self) -> None:
        if not self.mapped:
            return
        drv = _drv()
        torch.cuda.synchronize()
        for k in self.kinds.values():
            for va in k["vas"]:
                drv.unmap(va, k["size"])
            drv.release(k["handle"])
            k["handle"] = None
        self.mapped = False
        self.map_dummy(torch.cuda.current_device())


class LayerCache:
    """One MoE layer's rows, map and counters."""

    def __init__(self, idx: int, name: str, layer, runner):
        self.idx, self.name, self.layer, self.runner = idx, name, layer, runner
        self.rows: dict[str, dict] = {}      # kind -> {va, row, own_size, handle, where}
        self.phys = None                     # int64 [256, 1]
        self.load = None                     # int32 [256 + B]


class ExpertCache:
    _instance: "ExpertCache | None" = None

    def __init__(self, slots: int):
        self.slots = slots
        self.dev = torch.cuda.current_device()
        self.gran = _drv().granularity(self.dev)
        self.banks: list[Bank] = []        # one per layer
        self.layers: list[LayerCache] = []
        self.rows_where = "gpu"
        self.record = torch.ones((), dtype=torch.bool, device="cuda")
        # per layer: slot -> expert, and (layer idx, expert) -> slot
        self.slot_owner: list[list[int | None]] = []
        self.where: dict[tuple[int, int], int] = {}
        self.dummy = None
        ExpertCache._instance = self

    # ---- build (after load_model, before KV / graph capture) --------------------------------
    def build(self, model) -> dict:
        from vllm.distributed.eplb.eplb_state import EplbLayerState
        from vllm.model_executor.layers.quantization.utils.layer_utils import replace_parameter
        t0 = time.time()
        drv = _drv()
        drv.ensure_context(self.dev)
        runners = [m for m in model.modules() if type(m).__name__ == "MoERunner"]
        # The weights live in vLLM's sleep-mode allocator: one CUDA VMM allocation per segment, and
        # freed blocks stay in its pool. So an expert tensor that owns its whole segment is ALIASED
        # (the same physical memory mapped at our new address too), never copied.
        from vllm.device_allocator.cumem import CuMemAllocator
        import ctypes
        segs = {int(p): (int(d.handle[1]), int(d.handle[3])) for p, d in CuMemAllocator.get_instance().pointer_to_data.items()}
        self.aliased = self.copied = 0
        for runner in runners:
            layer = runner.routed_experts
            qm = getattr(layer, "quant_method", None)
            if type(qm).__name__ != "ModelOptNvFp4FusedMoE" or not hasattr(layer, "w13_weight"):
                continue                                        # e.g. the BF16 MTP draft experts
            if layer.w13_weight.shape[0] != N_EXPERTS:
                continue
            lc = LayerCache(len(self.layers), getattr(layer, "layer_name", "?"), layer, runner)
            bank = Bank(self.slots, self.gran)
            for kind in BIG:
                old = getattr(layer, kind)
                rest = tuple(old.shape[1:])
                row = old[0].numel() * old.element_size()
                own = N_EXPERTS * row
                assert own % self.gran == 0, (kind, own, self.gran)
                total = own + _round(self.slots * row, self.gran)
                va = drv.reserve(total)
                seg = segs.get(old.data_ptr())
                if seg is not None and seg[0] == own:
                    h = ctypes.c_uint64.from_address(seg[1]).value       # the allocator's handle
                    drv.map(va, own, h)
                    drv.set_access(va, own, self.dev)
                    # keep the old tensor alive: if torch freed it, the allocator would unmap and
                    # release this handle underneath us on the next empty_cache
                    alias = {"old_va": old.data_ptr(), "slot": seg[1], "keep": old.data}
                    self.aliased += 1
                else:                                                # shares a segment: copy (small)
                    h = drv.create(own, self.dev)
                    drv.map(va, own, h)
                    drv.set_access(va, own, self.dev)
                    memcpy(va, old.data_ptr(), own)
                    alias = None
                    self.copied += 1
                new = tensor_at(va, (N_EXPERTS + self.slots, *rest), old.dtype)
                lc.rows[kind] = {"va": va, "row": row, "own": own, "handle": h, "where": "gpu", "total": total,
                                 "alias": alias}
                bank.add(kind, row, va + own)
                torch.cuda.synchronize()
                replace_parameter(layer, kind, torch.nn.Parameter(new, requires_grad=False))
                del old
            fused = {}
            for kind in SMALL:
                old = getattr(layer, kind, None)
                if old is None or old.dim() == 0 or old.shape[0] != N_EXPERTS:
                    continue
                pad = old[:1].expand(self.slots, *old.shape[1:])
                new = torch.cat([old.data, pad]).contiguous()
                fused[kind] = new.clone()
                replace_parameter(layer, kind, torch.nn.Parameter(new, requires_grad=False))
            qm._build_moe_kernel(layer)                         # the kernel captures the new tensors
            # The rebuild re-runs FlashInferExperts.process_weights_after_loading, which multiplies
            # w13/w2_weight_scale_2 by the input scales IN PLACE: they were fused at load already.
            # Put the fused values back (in place: the kernel holds these tensors).
            for kind, val in fused.items():
                getattr(layer, kind).data.copy_(val)
            torch.cuda.synchronize()
            if not self.layers:
                log.warning("expert cache: first layer rebuilt, %d MiB free", torch.cuda.mem_get_info(self.dev)[0] >> 20)
            fe = qm.moe_kernel.fused_experts
            for attr in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit", "fake_input_scale"):
                t = getattr(fe, attr, None)
                if isinstance(t, torch.Tensor) and t.dim() == 1 and t.shape[0] == N_EXPERTS:
                    setattr(fe, attr, torch.cat([t, t[:1].expand(self.slots)]).contiguous())
            lc.phys = torch.arange(N_EXPERTS, dtype=torch.int64, device="cuda").unsqueeze(1).contiguous()
            lc.load = torch.zeros(N_EXPERTS + self.slots, dtype=torch.int32, device="cuda")
            st = EplbLayerState()
            st.expert_load_view = lc.load
            st.logical_to_physical_map = lc.phys
            st.logical_replica_count = torch.ones(N_EXPERTS, dtype=torch.int64, device="cuda")
            st.should_record_tensor = self.record
            st.num_unpadded_tokens_tensors = [None]
            runner.router.eplb_state = st
            self.layers.append(lc)
            self.banks.append(bank)
            self.slot_owner.append([None] * self.slots)
        t1 = time.time()
        for b in self.banks:
            b.dummy = self.dummy = self.dummy or _drv().create(self.gran, self.dev)
            b.map_dummy(self.dev)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(self.dev)
        out = {"dummy_map_s": round(time.time() - t1, 2), "layers": len(self.layers), "slots": self.slots, "aliased": self.aliased, "copied": self.copied, "bank_gib": round(self.bank_bytes() / 2**30, 2),
               "s": round(time.time() - t0, 1), "free_mib": free >> 20}
        log.warning("expert cache layout built: %s", out)
        return out

    def bank_bytes(self) -> int:
        return sum(b.bytes() for b in self.banks)

    def bank_map(self, on: bool) -> None:
        for b in self.banks:
            b.map(self.dev) if on else b.unmap()

    @property
    def bank_mapped(self) -> bool:
        return bool(self.banks) and self.banks[0].mapped

    # ---- rows: GPU <-> host (the master copy) -------------------------------------------------
    def move_rows(self, where: str) -> None:
        if where == self.rows_where:
            return
        drv = _drv()
        torch.cuda.synchronize()
        for lc in self.layers:
            for r in lc.rows.values():
                new = create_host(r["own"]) if where == "host" else drv.create(r["own"], self.dev)
                stage = drv.reserve(r["own"])
                drv.map(stage, r["own"], new)
                drv.set_access(stage, r["own"], self.dev)
                memcpy(stage, r["va"], r["own"])
                torch.cuda.synchronize()
                drv.unmap(stage, r["own"])
                drv.free_reserved(stage, r["own"])
                drv.unmap(r["va"], r["own"])
                if r["alias"]:                                   # the allocator's address maps it too
                    drv.unmap(r["alias"]["old_va"], r["own"])
                drv.release(r["handle"])
                drv.map(r["va"], r["own"], new)
                drv.set_access(r["va"], r["own"], self.dev)
                if r["alias"]:
                    import ctypes
                    drv.map(r["alias"]["old_va"], r["own"], new)
                    drv.set_access(r["alias"]["old_va"], r["own"], self.dev)
                    ctypes.c_uint64.from_address(r["alias"]["slot"]).value = new   # the allocator frees this one
                r["handle"], r["where"] = new, where
        torch.cuda.synchronize()
        self.rows_where = where

    # ---- slots ----------------------------------------------------------------------------------
    def place(self, layer: int, expert: int, slot: int, stream: int = 0) -> None:
        """Copy (layer, expert) into a bank slot and point the map at it (caller orders streams)."""
        lc = self.layers[layer]
        prev = self.slot_owner[layer][slot]
        if prev is not None:
            self.evict(layer, prev)
        for kind, r in lc.rows.items():
            memcpy(r["va"] + r["own"] + slot * r["row"], r["va"] + expert * r["row"], r["row"], stream)
        for kind in SMALL:
            t = getattr(lc.layer, kind, None)
            if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == N_EXPERTS + self.slots:
                t[N_EXPERTS + slot].copy_(t[expert])
        lc.phys[expert, 0] = N_EXPERTS + slot
        self.slot_owner[layer][slot] = expert
        self.where[(layer, expert)] = slot

    def evict(self, layer: int, expert: int) -> None:
        slot = self.where.pop((layer, expert), None)
        if slot is None:
            return
        self.layers[layer].phys[expert, 0] = expert
        self.slot_owner[layer][slot] = None

    def clear(self) -> None:
        for (l, e) in list(self.where):
            self.evict(l, e)

    def counts(self) -> torch.Tensor:
        """Logical use counts [layers, 256] (hits counted at their slot are folded back)."""
        out = torch.stack([lc.load[:N_EXPERTS].clone() for lc in self.layers]).to(torch.int64)
        for (l, e), s in self.where.items():
            out[l, e] += int(self.layers[l].load[N_EXPERTS + s])
        return out

    def reset_counts(self) -> None:
        for lc in self.layers:
            lc.load.zero_()


class ExpertCacheExtension:
    """collective_rpc methods (string args) for the expert cache."""

    def _ec(self) -> ExpertCache:
        ec = ExpertCache._instance
        if ec is None:
            raise RuntimeError("expert cache not built (PAPE_EXPERT_CACHE_SLOTS unset?)")
        return ec

    def ec_status(self) -> dict:
        ec = self._ec()
        free, _ = torch.cuda.mem_get_info(ec.dev)
        return {"layers": len(ec.layers), "slots": ec.slots, "bank_mapped": ec.bank_mapped,
                "bank_gib": round(ec.bank_bytes() / 2**30, 2), "rows": ec.rows_where, "cached": len(ec.where),
                "free_mib": free >> 20}

    def ec_bank(self, on: str) -> dict:
        ec = self._ec()
        if on == "1":
            ec.bank_map(True)
        else:
            ec.clear()
            torch.cuda.synchronize()
            ec.bank_map(False)
        return self.ec_status()

    def ec_rows(self, where: str) -> dict:
        t = time.time()
        self._ec().move_rows(where)
        return {**self.ec_status(), "s": round(time.time() - t, 2)}

    def ec_place_top(self, n: str) -> dict:
        """Static placement: each layer's n most-used experts by the counters so far."""
        ec = self._ec()
        c = ec.counts()
        ec.clear()
        n = min(int(n), ec.slots)
        top = torch.topk(c, n, dim=1).indices.tolist() if n else [[] for _ in ec.layers]
        t = time.time()
        for l, experts in enumerate(top):
            for slot, e in enumerate(experts):
                ec.place(l, e, slot)
        torch.cuda.synchronize()
        tot = int(c.sum())
        hit = sum(int(c[l, experts].sum()) for l, experts in enumerate(top) if experts)
        return {**self.ec_status(), "placed": n * len(top), "s": round(time.time() - t, 2),
                "static_hit_rate_on_counts": round(hit / max(tot, 1), 4)}

    def ec_place(self, layer: str, expert: str, slot: str) -> dict:
        ec = self._ec()
        ec.place(int(layer), int(expert), int(slot))
        torch.cuda.synchronize()
        return self.ec_status()

    def ec_zero_slot(self, slot: str) -> dict:
        ec = self._ec()
        s = int(slot)
        for lc in ec.layers[:1]:
            for r in lc.rows.values():
                _check(_cu().cuMemsetD8(_cu().CUdeviceptr(r["va"] + r["own"] + s * r["row"]), 0, r["row"]))
        torch.cuda.synchronize()
        return self.ec_status()

    def ec_clear(self) -> dict:
        self._ec().clear()
        torch.cuda.synchronize()
        return self.ec_status()

    def ec_counts(self, reset: str = "0") -> dict:
        ec = self._ec()
        c = ec.counts()
        if reset == "1":
            ec.reset_counts()
        per_layer = c.sum(1)
        s = torch.sort(c, dim=1, descending=True).values.double()
        cum = (s.cumsum(1) / s.sum(1, keepdim=True).clamp(min=1)).mean(0)
        return {"total": int(c.sum()), "per_layer_min": int(per_layer.min()), "per_layer_max": int(per_layer.max()),
                # mean fraction of a layer's uses covered by its top-k experts
                "coverage_top": {k: round(float(cum[k - 1]), 3) for k in (8, 16, 32, 64, 96, 128, 192)},
                "raw": c.tolist() if reset == "dump" else None}
