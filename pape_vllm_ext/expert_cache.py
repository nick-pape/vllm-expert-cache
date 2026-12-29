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
BIG = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")   # VMM-backed rows (NVFP4)
SMALL = ("w13_weight_scale_2", "w2_weight_scale_2", "w13_input_scale", "w2_input_scale")

# GPU memory in use (all processes) when the worker started loading the model: what the rest of
# the machine (desktop, other apps, this process's CUDA context) held before vLLM's own weights.
# Set by the plugin; PAPE_GPU_BUDGET_MIB caps vLLM's own use relative to it (docs/MARLIN.md).
# Our CUDA context already exists when it is taken (~900 MiB under WSL2), so the budget doesn't
# count it: to ring-fence a card that also drives a desktop, use PAPE_GPU_KEEP_FREE_MIB instead.
BASELINE: dict[str, int] = {}


def gpu_budget_room(dev: int, free: int, reserve: int) -> int | None:
    """Bytes the bank may still take under PAPE_GPU_BUDGET_MIB (None: no budget set).

    vLLM's own GPU use is estimated as (device memory in use now) - BASELINE["used"] (in use when
    the worker started loading the model: the desktop, other apps, this process's CUDA context).
    The bank may grow until vLLM's use + reserve reaches the budget. Under WSL2/WDDM per-process
    GPU memory isn't reported (nvidia-smi shows N/A), hence the device-wide difference: if other
    apps grow their GPU use after boot, the estimate counts it against vLLM (conservative)."""
    raw = os.environ.get("PAPE_GPU_BUDGET_MIB", "")
    if not raw or "used" not in BASELINE:
        if raw:
            log.warning("expert cache: PAPE_GPU_BUDGET_MIB set but no baseline was recorded; ignoring it")
        return None
    total = torch.cuda.mem_get_info(dev)[1]
    ours = (total - free) - BASELINE["used"]
    room = int(raw) * 2**20 - ours - reserve
    log.warning("expert cache: GPU budget %s MiB, vLLM uses ~%d MiB (baseline %d MiB held by others), "
                "reserve %d MiB -> bank room %d MiB", raw, ours >> 20, BASELINE["used"] >> 20,
                reserve >> 20, room >> 20)
    return max(0, room)


class NvFp4Backend:
    """ModelOpt NVFP4 experts on FlashInfer's CUTLASS MoE (Blackwell). The original path."""
    name = "nvfp4"
    big = BIG
    tactics = True              # FlashInfer tactic pinning applies (tactics.py)

    @staticmethod
    def matches(layer) -> bool:
        qm = getattr(layer, "quant_method", None)
        return (type(qm).__name__ == "ModelOptNvFp4FusedMoE" and hasattr(layer, "w13_weight")
                and layer.w13_weight.shape[0] == N_EXPERTS)

    @staticmethod
    def rebuild(ec: "ExpertCache", layer, qm, fused: dict) -> None:
        qm._build_moe_kernel(layer)                         # the kernel captures the new tensors
        # The rebuild re-runs FlashInferExperts.process_weights_after_loading, which multiplies
        # w13/w2_weight_scale_2 by the input scales IN PLACE: they were fused at load already.
        # Put the fused values back (in place: the kernel holds these tensors).
        for kind, val in fused.items():
            getattr(layer, kind).data.copy_(val)
        torch.cuda.synchronize()
        fe = qm.moe_kernel.fused_experts
        for attr in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit", "fake_input_scale"):
            t = getattr(fe, attr, None)
            if isinstance(t, torch.Tensor) and t.dim() == 1 and t.shape[0] == N_EXPERTS:
                setattr(fe, attr, torch.cat([t, t[:1].expand(ec.slots)]).contiguous())


class MarlinWNA16Backend:
    """compressed-tensors WNA16 (e.g. INT4 W4A16 group 128, symmetric) on vLLM's Marlin MoE
    kernel: Ampere/Ada (sm_80+), e.g. ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound on an RTX 3090.

    After process_weights_after_loading the Marlin-repacked tensors keep the expert dim first and
    contiguous per expert: w13_weight_packed [E, K/16, 2N*2] int32, w2_weight_packed [E, N/16,
    K*2] int32, w13/w2_weight_scale [E, groups, N] bf16 (marlin_moe_permute_scales). w13_weight /
    w2_weight are plain aliases of the packed params (re-pointed here). No per-expert small tensors
    for symmetric INT4 (no zero points, global scales or biases): asymmetric/bias layers are skipped."""
    name = "marlin_wna16"
    big = ("w13_weight_packed", "w2_weight_packed", "w13_weight_scale", "w2_weight_scale")
    tactics = False             # no FlashInfer autotuner on this path

    @staticmethod
    def matches(layer) -> bool:
        qm = getattr(layer, "quant_method", None)
        if type(qm).__name__ != "CompressedTensorsWNA16MoEMethod" or not getattr(qm, "is_marlin", False):
            return False
        p = getattr(layer, "w13_weight_packed", None)
        if p is None or p.shape[0] != N_EXPERTS:
            return False
        if any(getattr(layer, n, None) is not None for n in ("w13_weight_zero_point", "w2_weight_zero_point",
                                                              "w13_bias", "w2_bias")):
            log.warning("expert cache: %s has zero points or biases: not supported, left as is",
                        getattr(layer, "layer_name", "?"))
            return False
        return True

    @staticmethod
    def rebuild(ec: "ExpertCache", layer, qm, fused: dict) -> None:
        layer.w13_weight = layer.w13_weight_packed      # the modular kernel reads these names
        layer.w2_weight = layer.w2_weight_packed
        # fused_marlin_moe aligns tokens with moe_align_block_size(..., global_num_experts,
        # ignore_invalid_experts=True): rows >= global_num_experts (our bank / staging rows) would
        # be DROPPED silently. The router keeps its own count (256 logical experts); this one is
        # only the physical row count the kernel sees (= w13_weight.shape[0]).
        layer.global_num_experts = ec.rows_total
        qm._setup_kernel(layer)                         # kernel + quant config on the new tensors
        torch.cuda.synchronize()


BACKENDS = (NvFp4Backend, MarlinWNA16Backend)


def backend_of(layer):
    for be in BACKENDS:
        if be.matches(layer):
            return be
    return None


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


def memcpy_batch(dsts: list[int], srcs: list[int], sizes: list[int], stream: int) -> None:
    """Many pointer-to-pointer copies in one driver call (cuMemcpyBatchAsync, CUDA >= 12.8),
    executed in stream order as a whole. Not on the legacy default stream (0): the driver
    rejects it with CUDA_ERROR_INVALID_VALUE."""
    assert stream, "cuMemcpyBatchAsync needs a non-default stream"
    if not dsts:
        return
    cu = _cu()
    attr = cu.CUmemcpyAttributes()
    attr.srcAccessOrder = cu.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    res = cu.cuMemcpyBatchAsync([cu.CUdeviceptr(d) for d in dsts], [cu.CUdeviceptr(s) for s in srcs], sizes,
                                len(dsts), [attr], [0], 1, cu.CUstream(stream))
    err = res[0] if isinstance(res, tuple) else res
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemcpyBatchAsync: {err}")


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


# Experts created straight into host rows at load time (small GPUs, #9): data_ptr -> geometry.
BORN: dict[int, dict] = {}


def born_on_host(p: torch.Tensor, slots: int, stage: bool) -> torch.Tensor:
    """Move a freshly created expert parameter (on the GPU, during model construction) into the
    own rows of a cache layout range: reserve VA for own rows + bank (+ staging), back the own
    rows with pinned host memory, copy, and return a tensor of the SAME shape/dtype/size at that
    address. The loader and the in-place post-processing see an ordinary tensor."""
    drv = _drv()
    dev = torch.cuda.current_device()
    drv.ensure_context(dev)
    gran = drv.granularity(dev)
    row = p[0].numel() * p.element_size()
    own = p.shape[0] * row
    assert own % gran == 0, (tuple(p.shape), own)
    bank_size = _round(slots * row, gran)
    total = own + bank_size + (own if stage else 0)
    va = drv.reserve(total)
    h = create_host(own)
    drv.map(va, own, h)
    drv.set_access(va, own, dev)
    memcpy(va, p.data_ptr(), own)
    torch.cuda.synchronize()
    BORN[va] = {"handle": h, "own": own, "row": row, "total": total, "bank_size": bank_size}
    return tensor_at(va, tuple(p.shape), p.dtype)


class Bank:
    """One layer's bank: per tensor kind, B slot rows backed page by page (2 MiB). A page is either
    our own device memory or the shared dummy page, so every address stays valid and the bank can
    be resized while vLLM serves: `resize(n)` backs exactly the pages slots [0, n) need."""

    def __init__(self, slots: int, gran: int, dummy: int):
        self.slots, self.gran, self.dummy = slots, gran, dummy
        self.kinds: dict[str, dict] = {}     # kind -> {row, va, pages: [handle | None]}
        self.active = 0

    def add(self, kind: str, row: int, va: int) -> None:
        self.kinds[kind] = {"row": row, "va": va, "pages": [None] * (_round(self.slots * row, self.gran) // self.gran)}

    @property
    def mapped(self) -> bool:
        return self.active > 0

    def bytes(self, n: int | None = None) -> int:
        n = self.slots if n is None else n
        return sum(_round(n * k["row"], self.gran) for k in self.kinds.values())

    def map_dummy(self, dev: int) -> None:
        drv = _drv()
        for k in self.kinds.values():
            for i in range(len(k["pages"])):
                drv.map(k["va"] + i * self.gran, self.gran, self.dummy)
            drv.set_access(k["va"], len(k["pages"]) * self.gran, dev)

    def resize(self, n: int, dev: int) -> None:
        """Back slots [0, n) with real pages and the rest with the dummy. The caller has evicted
        every expert in slots >= n and synchronised."""
        drv = _drv()
        before = {name: list(k["pages"]) for name, k in self.kinds.items()}
        try:
            self._resize_pages(n, dev, drv)
        except Exception:
            # put back exactly the pages that existed before (dummy-backed otherwise)
            for name, k in self.kinds.items():
                for i, h in enumerate(k["pages"]):
                    if h is not None and before[name][i] is None:
                        va = k["va"] + i * self.gran
                        drv.unmap(va, self.gran)
                        drv.release(h)
                        drv.map(va, self.gran, self.dummy)
                        drv.set_access(va, self.gran, dev)
                        k["pages"][i] = None
            raise
        self.active = n

    def _resize_pages(self, n: int, dev: int, drv) -> None:
        for k in self.kinds.values():
            need = _round(n * k["row"], self.gran) // self.gran
            for i, h in enumerate(k["pages"]):
                va = k["va"] + i * self.gran
                if i < need and h is None:
                    new = drv.create(self.gran, dev)
                    drv.unmap(va, self.gran)
                    drv.map(va, self.gran, new)
                    drv.set_access(va, self.gran, dev)
                    k["pages"][i] = new
                elif i >= need and h is not None:
                    drv.unmap(va, self.gran)
                    drv.release(h)
                    drv.map(va, self.gran, self.dummy)
                    drv.set_access(va, self.gran, dev)
                    k["pages"][i] = None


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
        self.dummy = _drv().create(self.gran, self.dev)
        self.active = 0                      # bank slots per layer currently backed by memory
        self.load_all = None                 # int32 [layers, 256 + B]: every layer's counters
        self.trace = None                    # per-step routing trace while recording
        self.pending: list = []              # (event, pinned counters, ntok) not yet read
        self.prev = None
        self.engine = None                   # the live policy engine (cache mode)
        self.profile = "full"
        self.boot_pending = False
        # Prefill staging (#208 follow-up 3): rows [256+B, 512+B) per layer, backed in cache/offloaded
        # mode by two buffers alternating between layers; big eager steps read experts from there.
        self.stage = os.environ.get("PAPE_EXPERT_CACHE_STAGE", "0") == "1"
        self.rows_total = N_EXPERTS + slots + (N_EXPERTS if self.stage else 0)
        self.stager = None
        self.backend = None                  # NvFp4Backend | MarlinWNA16Backend, set by build()
        # #5: host rows per layer in cache mode (256 = every expert keeps its host row)
        self.host_rows = int(os.environ.get("PAPE_EXPERT_CACHE_HOST_ROWS", str(N_EXPERTS)))
        self.pool = None
        self.pool_tried = False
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
        self.aliased = self.copied = self.tail_aliased = self.born = 0
        self.copied_info: list[dict] = []
        found = [(r, backend_of(r.routed_experts)) for r in runners]
        kinds = {be.name for _, be in found if be is not None}
        if len(kinds) > 1:
            raise RuntimeError(f"expert cache: mixed MoE backends {kinds}; one per model is supported")
        moe = [r for r, be in found if be is not None]          # skips e.g. the MTP draft's experts
        be = self.backend = next((b for _, b in found if b is not None), None)
        # Marlin (no load-time 'born on host' path): with a cache/offloaded boot profile, the
        # experts are loaded on the GPU as usual and moved into host rows here, one layer at a time
        # (the whole model must fit on the GPU once, at load; docs/MARLIN.md).
        host_build = (not BORN and be is MarlinWNA16Backend
                      and os.environ.get("PAPE_EXPERT_CACHE_BOOT_PROFILE", "none") in ("cache", "offloaded"))
        host_mode = bool(BORN) or host_build
        self.load_all = torch.zeros(len(moe), N_EXPERTS + self.slots, dtype=torch.int32, device="cuda")
        self.phys_all = torch.arange(N_EXPERTS, dtype=torch.int64, device="cuda").repeat(len(moe), 1).unsqueeze(2).contiguous()
        for runner in moe:
            layer = runner.routed_experts
            qm = getattr(layer, "quant_method", None)
            lc = LayerCache(len(self.layers), getattr(layer, "layer_name", "?"), layer, runner)
            bank = Bank(self.slots, self.gran, self.dummy)
            for kind in be.big:
                old = getattr(layer, kind)
                rest = tuple(old.shape[1:])
                row = old[0].numel() * old.element_size()
                own = N_EXPERTS * row
                assert own % self.gran == 0, (kind, own, self.gran)
                bank_size = _round(self.slots * row, self.gran)
                assert not self.stage or bank_size == self.slots * row, "staging needs B % 32 == 0"
                total = own + bank_size + (own if self.stage else 0)
                p0 = old.data_ptr()
                if p0 in BORN:
                    # Born in host rows at load time (#9): already our layout; adopt as is.
                    b = BORN.pop(p0)
                    assert (b["own"], b["row"], b["total"]) == (own, row, total), (kind, b, own, row, total)
                    new = tensor_at(p0, (self.rows_total, *rest), old.dtype)
                    lc.rows[kind] = {"va": p0, "row": row, "own": own, "handle": b["handle"], "where": "host",
                                     "total": total, "stage_va": p0 + own + bank_size if self.stage else None,
                                     "alias": None}
                    bank.add(kind, row, p0 + own)
                    torch.cuda.synchronize()
                    replace_parameter(layer, kind, torch.nn.Parameter(new, requires_grad=False))
                    self.born += 1
                    del old
                    continue
                host = max((b for b in segs if b <= p0), default=None)
                tail = (not host_mode and host is not None and host != p0 and p0 + own == host + segs[host][0])
                if tail:
                    # The tensor is the tail of a segment shared with another weight (13 layers'
                    # w2_weight_scale after their shared expert): map the WHOLE segment just before
                    # our rows, so they alias it and the bank still starts where the segment ends.
                    # These rows stay on the GPU in every profile (the shared expert runs per token).
                    off = p0 - host
                    base = drv.reserve(off + total)
                    h = ctypes.c_uint64.from_address(segs[host][1]).value
                    drv.map(base, segs[host][0], h)
                    drv.set_access(base, segs[host][0], self.dev)
                    va = base + off
                    alias = {"old_va": host, "slot": segs[host][1], "keep": old.data, "pinned_gpu": True}
                    self.aliased += 1
                    self.tail_aliased += 1
                    new = tensor_at(va, (self.rows_total, *rest), old.dtype)
                    lc.rows[kind] = {"va": va, "row": row, "own": own, "handle": h, "where": "gpu", "total": total,
                                     "stage_va": va + own + bank_size if self.stage else None, "alias": alias}
                    bank.add(kind, row, va + own)
                    torch.cuda.synchronize()
                    replace_parameter(layer, kind, torch.nn.Parameter(new, requires_grad=False))
                    del old
                    continue
                va = drv.reserve(total)
                seg = segs.get(old.data_ptr())
                if not host_mode and seg is not None and seg[0] == own:
                    h = ctypes.c_uint64.from_address(seg[1]).value       # the allocator's handle
                    drv.map(va, own, h)
                    drv.set_access(va, own, self.dev)
                    # keep the old tensor alive: if torch freed it, the allocator would unmap and
                    # release this handle underneath us on the next empty_cache
                    alias = {"old_va": old.data_ptr(), "slot": seg[1], "keep": old.data}
                    self.aliased += 1
                elif host_mode:
                    # Guard (#9): post-processing replaced a born tensor with a GPU one (storage size
                    # changed). Copy it into host rows so the GPU budget holds; log it loudly.
                    # Marlin host_build: the normal path (loaded on the GPU, moved to host here).
                    if not host_build:
                        log.warning("expert cache: %s.%s came back on the GPU after load; moving it to host", lc.name, kind)
                    h = create_host(own)
                    drv.map(va, own, h)
                    drv.set_access(va, own, self.dev)
                    memcpy(va, old.data_ptr(), own)
                    torch.cuda.synchronize()
                    new = tensor_at(va, (self.rows_total, *rest), old.dtype)
                    lc.rows[kind] = {"va": va, "row": row, "own": own, "handle": h, "where": "host", "total": total,
                                     "stage_va": va + own + bank_size if self.stage else None, "alias": None}
                    bank.add(kind, row, va + own)
                    replace_parameter(layer, kind, torch.nn.Parameter(new, requires_grad=False))
                    self.copied += 1
                    del old
                    continue
                else:                                                # shares a segment: copy (small)
                    p0 = old.data_ptr()
                    host = max((b for b in segs if b <= p0), default=None)
                    if host is not None:
                        names = [n for n, t in model.named_parameters() if t.is_cuda and host <= t.data_ptr() < host + segs[host][0]]
                        self.copied_info.append({"kind": kind, "layer": lc.name, "seg_size": segs[host][0], "offset": p0 - host,
                                                 "own": own, "others": [n for n in names if not n.endswith(kind)][:3]})
                    h = drv.create(own, self.dev)
                    drv.map(va, own, h)
                    drv.set_access(va, own, self.dev)
                    memcpy(va, old.data_ptr(), own)
                    alias = None
                    self.copied += 1
                new = tensor_at(va, (self.rows_total, *rest), old.dtype)
                lc.rows[kind] = {"va": va, "row": row, "own": own, "handle": h, "where": "gpu", "total": total,
                                 "stage_va": va + own + bank_size if self.stage else None,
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
                parts = [old.data, pad] + ([old.data] if self.stage else [])   # staging rows: e -> 256+B+e
                new = torch.cat(parts).contiguous()
                fused[kind] = new.clone()
                replace_parameter(layer, kind, torch.nn.Parameter(new, requires_grad=False))
            be.rebuild(self, layer, qm, fused)
            if be is MarlinWNA16Backend:
                # The old GPU tensors are now unreferenced (the w13/w2_weight aliases were re-pointed
                # in rebuild): give them back before the next layer, or torch's cache holds every
                # layer's old experts while the copies (VMM, outside torch) need the same memory.
                torch.cuda.empty_cache()
            if not self.layers:
                log.warning("expert cache: first layer rebuilt (%s), %d MiB free", be.name,
                            torch.cuda.mem_get_info(self.dev)[0] >> 20)
            lc.phys = self.phys_all[len(self.layers)]          # [256, 1], a contiguous view
            lc.load = self.load_all[len(self.layers)]          # a contiguous row view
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
        if host_mode:
            self.rows_where = "host"
            self.profile = "offloaded"
        t1 = time.time()
        for b in self.banks:
            b.map_dummy(self.dev)
        if self.stage:
            self.stager = Stager(self)
            self.stager.map_dummy()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(self.dev)
        out = {"backend": be.name if be else None, "host_build": host_build,
               "dummy_map_s": round(time.time() - t1, 2), "layers": len(self.layers), "slots": self.slots, "aliased": self.aliased, "copied": self.copied, "tail_aliased": self.tail_aliased, "born_on_host": self.born, "bank_gib": round(self.bank_bytes() / 2**30, 2),
               "s": round(time.time() - t0, 1), "free_mib": free >> 20}
        log.warning("expert cache layout built: %s", out)
        for ci in self.copied_info[:3]:
            log.warning("expert cache: copied (shares a segment): %s", ci)
        return out

    def bank_bytes(self, n: int | None = None) -> int:
        return sum(b.bytes(n) for b in self.banks)

    def grow_room(self, n_new: int) -> tuple[bool, int, int]:
        """Whether growing the bank to n_new slots fits: (ok, needed bytes, free bytes). Releases
        PyTorch's cached-but-free blocks first (heavy prefills leave a lot behind)."""
        need = self.bank_bytes(n_new) - self.bank_bytes(self.active)
        if need <= 0:
            return True, 0, 0
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(self.dev)
        return free >= need + 256 * 2**20, need, free

    def resize(self, n: int) -> dict:
        """Back n slots per layer (0..B) while serving: evict what lives in dropped slots first.
        With an engine running, the engine does it (#4: keeps its learned state). A grow that
        doesn't fit is refused before anything changes."""
        n = max(0, min(int(n), self.slots))
        ok, need, free = self.grow_room(n)
        if not ok:
            return {"refused": True, "why": f"growing to {n} slots needs {need >> 20} MiB (+256), {free >> 20} MiB free",
                    "from": self.active, "to": self.active}
        if self.engine is not None:
            r = self.engine.resize(n)
            if r.get("refused") and self.pool is not None and self.pool.active and n < self.active:
                # #5: a smaller bank needs more host rows: grow the pool (re-compact), then retry
                # re-compact leaving one free row per expert the shrink drops (+ the usual reserve)
                base = self.pool.reserve
                drop = self.active - n
                want = min(N_EXPERTS, N_EXPERTS - n + base)
                g = self.set_host_rows(want, reserve=drop + base)
                if g.get("refused"):
                    return {**r, "pool_grow": g}
                r = self.engine.resize(n)
                if self.pool is not None:
                    self.pool.reserve = base
                r["pool_grown_to"] = self.host_rows
            return r
        t = time.time()
        for l, owners in enumerate(self.slot_owner):
            for slot in range(n, self.slots):
                if owners[slot] is not None:
                    self.evict(l, owners[slot])
        torch.cuda.synchronize()             # no step may still read a dropped slot
        for b in self.banks:
            b.resize(n, self.dev)
        torch.cuda.synchronize()
        self.active = n
        return {"slots": n, "gib": round(self.bank_bytes(n) / 2**30, 2), "s": round(time.time() - t, 2)}

    def bank_map(self, on: bool) -> None:
        self.resize(self.slots if on else 0)

    @property
    def bank_mapped(self) -> bool:
        return self.active > 0

    # ---- rows: GPU <-> host (the master copy) -------------------------------------------------
    def move_rows(self, where: str) -> None:
        if where == self.rows_where:
            return
        drv = _drv()
        torch.cuda.synchronize()
        for lc in self.layers:
            for r in lc.rows.values():
                if r["alias"] and r["alias"].get("pinned_gpu"):
                    continue                     # shares its segment with the shared expert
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
        assert slot < self.active, (slot, self.active)
        lc = self.layers[layer]
        prev = self.slot_owner[layer][slot]
        if prev is not None:
            self.evict(layer, prev)
        for kind, r in lc.rows.items():
            memcpy(r["va"] + r["own"] + slot * r["row"], r["va"] + expert * r["row"], r["row"], stream)
        for kind in SMALL:
            t = getattr(lc.layer, kind, None)
            if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == self.rows_total:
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
        """Everything back to the host rows (identity map), all slots free."""
        self.engine = None
        torch.cuda.synchronize()
        self.phys_all.copy_(torch.arange(N_EXPERTS, device="cuda").repeat(len(self.layers), 1).unsqueeze(2))
        self.where.clear()
        for owners in self.slot_owner:
            owners[:] = [None] * len(owners)
        torch.cuda.synchronize()

    def place_top(self, n: int) -> float:
        """Static placement of each layer's n most-used experts (the counters since boot are the prior).
        Returns the share of counted uses those experts covered."""
        c = self.counts()
        self.clear()
        n = min(int(n), self.active)
        if not n:
            return 0.0
        top = torch.topk(c, n, dim=1).indices.tolist()
        for l, experts in enumerate(top):
            for slot, e in enumerate(experts):
                self.place(l, e, slot)
        torch.cuda.synchronize()
        tot = int(c.sum())
        return sum(int(c[l, experts].sum()) for l, experts in enumerate(top)) / max(tot, 1)

    def boot_cache(self) -> dict:
        """Start in cache mode (#9): experts already in host RAM. The bank (and staging) are backed on
        the FIRST engine step, i.e. after vLLM's warm-up, autotuning and CUDA graph capture, which
        need transient memory of their own: backing them at load time put the boot peak ~4.8 GiB
        higher. The bank's addresses are dummy-backed until then, so graphs stay valid."""
        assert self.rows_where == "host", "boot_cache needs the experts in host RAM"
        self.profile = "cache"
        self.boot_pending = True
        log.warning("expert cache: cache mode; bank backed on the first step")
        return {"profile": "cache", "deferred": True}

    def _boot_now(self) -> dict:
        self.boot_pending = False
        t = time.time()
        if self.stager is not None:
            self.stager.enable(True)
        want = int(os.environ.get("PAPE_EXPERT_CACHE_ACTIVE", self.slots))
        # The largest bank up to ACTIVE that leaves PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB free for
        # prefill activations (a refused grow used to leave the engine with an empty bank).
        torch.cuda.empty_cache()
        free0, _ = torch.cuda.mem_get_info(self.dev)
        reserve = int(os.environ.get("PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB", "768")) * 2**20
        # PAPE_GPU_KEEP_FREE_MIB: device memory to leave free after the bank (a ring-fence for a
        # card that also drives a desktop). Device-wide, so it covers our own CUDA context too,
        # which PAPE_GPU_BUDGET_MIB's baseline doesn't. Prefill peaks dip ~150 MiB below it.
        keep_free = int(os.environ.get("PAPE_GPU_KEEP_FREE_MIB", "0")) * 2**20
        budget = free0 - max(reserve, keep_free)
        cap = gpu_budget_room(self.dev, free0, reserve)
        if cap is not None:
            budget = min(budget, cap)
        n = max((k for k in range(min(want, self.slots) + 1) if self.bank_bytes(k) <= budget), default=0)
        self.resize(n)
        self.engine = Engine(self, os.environ.get("PAPE_EXPERT_CACHE_POLICY", "classlru"),
                             int(os.environ.get("PAPE_EXPERT_CACHE_BUDGET", "2")))
        self.profile = "cache"
        free, _ = torch.cuda.mem_get_info(self.dev)
        out = {"profile": "cache", "slots": n, "wanted": want, "gib": round(self.bank_bytes(n) / 2**30, 2),
               "staging": bool(self.stager and self.stager.active), "staging_mib": (self.stager.bytes() >> 20) if self.stager else 0,
               "free_mib": free >> 20, "s": round(time.time() - t, 2)}
        log.warning("expert cache: bank backed (first step): %s", out)
        return out

    def set_profile(self, profile: str) -> dict:
        """full: all experts on the GPU. offloaded: all on host. cache: on host + a bank of
        PAPE_EXPERT_CACHE_ACTIVE (default: all B) slots per layer, warm-started from the counters,
        kept current by the engine (policy PAPE_EXPERT_CACHE_POLICY, default lru)."""
        t = time.time()
        if profile not in ("full", "offloaded", "cache"):
            raise ValueError("profile must be full, offloaded or cache")
        self.boot_pending = False
        if self.pool is not None and self.pool.active:
            self.pool.deactivate()               # profile switches run on identity host rows
            self.pool_tried = False              # re-compacted once the new bank fills
        self.clear()
        self.resize(0)
        if self.stager is not None:
            self.stager.enable(False)
        if profile == "full":
            self.move_rows("gpu")
            self.profile = "full"
            return {"profile": "full", "s": round(time.time() - t, 2)}
        self.move_rows("host")
        if self.stager is not None:
            self.stager.enable(True)
        if profile == "offloaded":
            self.profile = "offloaded"
            return {"profile": "offloaded", "s": round(time.time() - t, 2)}
        n = int(os.environ.get("PAPE_EXPERT_CACHE_ACTIVE", self.slots))
        self.resize(n)
        cover = self.place_top(n)
        self.engine = Engine(self, os.environ.get("PAPE_EXPERT_CACHE_POLICY", "lru"),
                             int(os.environ.get("PAPE_EXPERT_CACHE_BUDGET", "2")))
        self.profile = "cache"
        return {"profile": "cache", "slots": n, "gib": round(self.bank_bytes(n) / 2**30, 2),
                "warm_cover": round(cover, 3), "s": round(time.time() - t, 2)}

    # ---- per-step hook (plugin wraps Worker.execute_model) ------------------------------------
    def on_step(self, ntok: int) -> None:
        if self.boot_pending:
            # The first step may run under torch.inference_mode (vLLM's worker loop); the engine's
            # buffers must be ordinary tensors, since later steps update them outside it.
            with torch.inference_mode(False):
                self._boot_now()
        if self.engine is not None:
            self.engine.on_step(ntok)
            if self.host_rows < N_EXPERTS and not self.pool_tried and self.engine.stats["steps"] >= 200 \
                    and int((self.engine.owner[:, :self.active] >= 0).sum()) >= self.active * len(self.layers):
                self.pool_tried = True    # bank full: compact the host rows (#5)
                with torch.inference_mode(False):
                    self.set_host_rows(self.host_rows)
            return                       # the engine records the trace itself (it folds bank hits)
        if self.trace is None:
            return
        self._drain(block=False)
        buf = torch.empty_like(self.load_all, device="cpu", pin_memory=True)
        buf.copy_(self.load_all, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.pending.append((ev, buf, ntok))

    def set_host_rows(self, n: int, reserve: int | None = None) -> dict:
        """#5: host rows per layer. < 256 activates the host pool (needs the engine and a full
        bank); 256 returns to one host row per expert."""
        from pape_vllm_ext.host_pool import HostPool
        n = int(n)
        if n >= N_EXPERTS:
            self.host_rows = N_EXPERTS
            return self.pool.deactivate() if self.pool is not None else {"active": False}
        if self.pool is not None and self.pool.active:
            self.pool.deactivate()
        self.host_rows = n
        self.pool = HostPool(self, n, reserve if reserve is not None else int(os.environ.get("PAPE_EXPERT_CACHE_HOST_RESERVE", "6")))
        try:
            return self.pool.activate()
        except Exception as e:
            log.warning("expert cache: host pool not activated: %r", e)
            return {"refused": True, "why": repr(e)}

    def _drain(self, block: bool) -> None:
        while self.pending and (block or self.pending[0][0].query()):
            ev, buf, ntok = self.pending.pop(0)
            ev.synchronize()
            cur = buf[:, :N_EXPERTS].to(torch.int64)
            if self.prev is not None:
                d = cur - self.prev
                used = [torch.nonzero(row).flatten().tolist() for row in d]
                cnt = [row[row > 0].tolist() for row in d]
                self.trace.append((ntok, used, cnt))
            self.prev = cur

    def trace_start(self) -> None:
        self.trace, self.pending, self.prev = [], [], None

    def trace_stop(self, path: str) -> dict:
        import pickle
        if self.engine is None:
            self._drain(block=True)
        tr, self.trace = self.trace, None
        with open(path, "wb") as f:
            pickle.dump({"layers": len(self.layers), "experts": N_EXPERTS, "steps": tr}, f)
        return {"steps": len(tr), "path": path, "decode_steps": sum(1 for t in tr if t[0] <= 64)}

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
        return {"layers": len(ec.layers), "slots": ec.slots, "active": ec.active, "bank_mapped": ec.bank_mapped,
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
        n = min(int(n), ec.active)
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

    # ---- live resize API (#4) ------------------------------------------------------------------
    def set_bank_slots(self, n: str) -> dict:
        """Resize the bank to n slots per layer while serving, keeping what the engine learned.
        offloaded + n > 0 -> cache mode (engine starts on the new slots); cache + n = 0 -> the
        engine idles with no bank; refused in full (every expert is on the GPU already)."""
        ec = self._ec()
        n = max(0, min(int(n), ec.slots))
        if ec.profile == "full":
            return {**self.bank_info(), "refused": True, "why": "profile full: all experts are on the GPU"}
        if ec.boot_pending:
            with torch.inference_mode(False):
                ec._boot_now()
        with torch.inference_mode(False):
            r = ec.resize(n)
            if r.get("refused"):
                return {**self.bank_info(), "refused": True, "why": r["why"]}
            if ec.engine is None and n > 0:
                ec.engine = Engine(ec, os.environ.get("PAPE_EXPERT_CACHE_POLICY", "classlru"),
                                   int(os.environ.get("PAPE_EXPERT_CACHE_BUDGET", "2")))
                ec.profile = "cache"
        return {**self.bank_info(), "resize": r}

    def set_bank_bytes(self, nbytes: str) -> dict:
        """The largest bank that fits in nbytes."""
        ec = self._ec()
        b = int(float(nbytes))
        n = max((k for k in range(ec.slots + 1) if ec.bank_bytes(k) <= b), default=0)
        return self.set_bank_slots(str(n))

    def fit_bank(self, free_bytes: str, margin_bytes: str = str(256 * 2**20)) -> dict:
        """Size the bank so at least free_bytes (+ margin) of GPU memory stays free: the call a GPU
        arbiter makes ("give me X GiB")."""
        ec = self._ec()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(ec.dev)
        budget = free + ec.bank_bytes(ec.active) - int(float(free_bytes)) - int(float(margin_bytes))
        n = max((k for k in range(ec.slots + 1) if ec.bank_bytes(k) <= budget), default=0)
        r = self.set_bank_slots(str(n))
        r["fit"] = {"want_free_mib": int(float(free_bytes)) >> 20, "free_mib": torch.cuda.mem_get_info(ec.dev)[0] >> 20}
        return r

    def bank_info(self) -> dict:
        ec = self._ec()
        free, _ = torch.cuda.mem_get_info(ec.dev)
        return {"profile": ec.profile, "slots": ec.active, "max_slots": ec.slots,
                "bank_mib": ec.bank_bytes(ec.active) >> 20, "mib_per_32_slots": ec.bank_bytes(32) >> 20,
                "free_mib": free >> 20, "engine": ec.engine.status() if ec.engine else None}

    def ec_tactic_bench(self, where: str = "host", ms: str = "2,4,8,16", candidates: str = "", reps: str = "20") -> dict:
        """Time one MoE layer per forced tactic (eager) with the weights where they live: where=host
        (every expert a cache miss) or bank (all hits). candidates: "g1=12,g2=44,..."."""
        from pape_vllm_ext import tactics
        ec = self._ec()
        cand = [(c.split("=")[0].replace("g", "gemm"), int(c.split("=")[1])) for c in candidates.split(",") if "=" in c]
        if where == "bank" and ec.active < 64:
            return {"error": "bank needs >= 64 active slots for where=bank"}
        rows = (0, 256) if where == "host" else (256, 256 + min(ec.active, 64))
        res = tactics.bench_layer(ec.layers[0].layer, [int(x) for x in ms.split(",")], cand, rows, int(reps))
        out = {"where": where, "rows": ec.rows_total, "pinned": {g: dict(v) for g, v in tactics.TABLE.items()}}
        for m, r in res.items():
            out[str(m)] = {"ms": {k: round(v, 4) for k, v in r.items()}, "best": min(r, key=r.get) if r else None}
        return out

    def ec_bw(self, experts: str = "40,80", reps: str = "5") -> dict:
        """#5 pre-bench: time batched copies of real expert rows the way the engine issues them
        (one cuMemcpyBatchAsync on a side stream, every per-expert tensor row): host rows -> a GPU
        scratch buffer (promotion direction) and GPU -> a pinned host scratch buffer (the eviction
        copy an exclusive cache would need). Needs the experts in host rows."""
        ec = self._ec()
        if ec.rows_where != "host":
            return {"error": "needs the experts in host rows (cache/offloaded)"}
        lc = ec.layers[0]
        per = [(r["va"], r["row"]) for r in lc.rows.values()]
        out = {"bytes_per_expert": sum(rb for _, rb in per)}
        side = torch.cuda.Stream()
        for n in [int(x) for x in experts.split(",")]:
            total = n * out["bytes_per_expert"]
            gpu = torch.empty(total, dtype=torch.uint8, device="cuda")
            host = torch.empty(total, dtype=torch.uint8, pin_memory=True)
            res = {}
            for name in ("h2d", "d2h"):
                ms = []
                for k in range(int(reps)):
                    dsts, srcs, sizes = [], [], []
                    off = 0
                    for i in range(n):
                        e = (i * 7 + k) % N_EXPERTS
                        for va, rb in per:
                            if name == "h2d":
                                dsts.append(gpu.data_ptr() + off); srcs.append(va + e * rb)
                            else:
                                dsts.append(host.data_ptr() + off); srcs.append(gpu.data_ptr() + off)
                            sizes.append(rb); off += rb
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(side)
                    memcpy_batch(dsts, srcs, sizes, side.cuda_stream)
                    b.record(side)
                    b.synchronize()
                    ms.append(a.elapsed_time(b))
                ms.sort()
                res[name] = {"ms_median": round(ms[len(ms) // 2], 3), "gb_s": round(total / (ms[len(ms) // 2] / 1000) / 1e9, 1)}
            out[str(n)] = res
            del gpu, host
        return out

    def ec_check(self) -> dict:
        ec = self._ec()
        return ec.engine.check() if ec.engine else {"ok": True, "engine": None}

    def ec_resize(self, n: str) -> dict:
        return self.set_bank_slots(n)

    def ec_record(self, on: str) -> dict:
        self._ec().record.fill_(on == "1")
        return self.ec_status()

    def ec_trace(self, cmd: str) -> dict:
        ec = self._ec()
        if cmd == "start":
            ec.trace_start()
            return {"trace": "recording"}
        return ec.trace_stop(cmd)          # cmd = output path

    def ec_engine(self, cmd: str) -> dict:
        """'start:<policy>:<budget>' | 'stop' | 'status'."""
        ec = self._ec()
        if cmd.startswith("start"):
            _, pol, budget = (cmd.split(":") + ["classlru", "2"])[:3]
            ec.engine = Engine(ec, pol or "classlru", int(budget or 2))
        elif cmd == "stop":
            ec.engine = None
        return ec.engine.status() if ec.engine else {"engine": None}

    def set_host_rows(self, n: str) -> dict:
        """#5: host expert rows per layer in cache mode (256 = all; 256 - bank + 6 = the minimum)."""
        r = self._ec().set_host_rows(int(n))
        return {**r, "pool": self._ec().pool.status() if self._ec().pool else None}

    def ec_cache_size(self, n: str) -> dict:
        """Cache mode at n slots/layer: stop the engine, resize, warm-start from the counters,
        restart the engine (a clean restart; resizing under a live engine is the next step)."""
        ec = self._ec()
        if ec.pool is not None and ec.pool.active:
            ec.pool.deactivate()                  # static placement works on identity host rows
            ec.pool_tried = False
        t = time.time()
        ec.engine = None
        ec.resize(int(n))
        cover = ec.place_top(int(n))
        if int(n):
            ec.engine = Engine(ec, os.environ.get("PAPE_EXPERT_CACHE_POLICY", "classlru"),
                               int(os.environ.get("PAPE_EXPERT_CACHE_BUDGET", "2")))
        return {**self.ec_status(), "warm_cover": round(cover, 3), "s": round(time.time() - t, 2)}

    def ec_stage_min(self, n: str) -> dict:
        """Tokens per step above which prefill staging is used (a huge value turns it off)."""
        st = self._ec().stager
        if st is None:
            return {"stager": None}
        st.min_tok = int(n)
        return {"min_tok": st.min_tok, "active": st.active, "rows": st.cap, "bufs": st.nbuf,
                "mib": st.bytes() >> 20, **st.stats}

    def ec_info(self) -> dict:
        ec = self._ec()
        return {"copied": ec.copied_info, "rows_total": ec.rows_total, "stage": ec.stage}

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


class Engine:
    """Swaps experts in and out of the bank while vLLM serves (cache mode).

    Per engine step (called after Worker.execute_model enqueued the step):
      1. async copy of every layer's use counters into a pinned ring buffer (no sync);
      2. for each earlier step whose copy has landed: fold bank-slot counts back to experts and run
         the policy for all layers at once (VecClassLRU: a few CPU tensor ops, ~0.6 ms);
      3. evictions: the map entry goes back to the host row at once (H2D on the compute stream,
         ordered before any later step); the slot is reused only after an event recorded behind
         that upload has completed, i.e. once no step can still read it;
      4. promotions: copied host row -> free slot on a side stream; the map entry is pointed at
         the slot on a LATER step, once the copy's own event has completed.
    The compute stream never waits on a copy, and the host never blocks."""

    RING = 16

    def __init__(self, ec: "ExpertCache", policy: str = "classlru", budget: int = 2, prefill_tok: int = 64,
                 half_life: float = 64.0):
        from pape_vllm_ext.cache_policy import VecClassLRU
        torch.set_num_threads(1) if torch.get_num_threads() > 8 else None
        self.ec, self.budget, self.prefill_tok = ec, budget, prefill_tok
        self.policy_name = "classlru"
        L, B = len(ec.layers), ec.slots
        self.L, self.B = L, B
        self.pol = VecClassLRU(L, ec.active, half_life, budget)
        self.owner = torch.full((L, B), -1, dtype=torch.int64)          # slot -> expert (-1 free)
        for l in range(L):
            for slot, e in enumerate(ec.slot_owner[l]):
                if e is not None:
                    self.owner[l, slot] = e
                    self.pol.res[l, e] = True
        self.side = torch.cuda.Stream()
        self.t = 0
        self.cbuf = [torch.empty(L, N_EXPERTS + B, dtype=torch.int32, pin_memory=True) for _ in range(self.RING)]
        self.mbuf = [torch.empty_like(ec.phys_all, device="cpu", pin_memory=True) for _ in range(self.RING)]
        self.cfree = list(range(self.RING))
        self.mfree = [(None, i) for i in range(self.RING)]
        self.ring: list = []                       # (event, cbuf idx, ntok, owner snapshot)
        self.prev = None
        self.free: list[list[int]] = [[s for s in range(ec.active) if ec.slot_owner[l][s] is None] for l in range(L)]
        self.reserved: list[tuple] = []            # (event, [(l, slot)]) reusable once event done
        self.inflight: list[tuple] = []            # (event, [(l, e, slot)]) to publish once done
        self.last_copy: dict = {}                  # (l, slot) -> event of the newest copy into it
        self.phys_host = ec.phys_all.cpu()
        # copy geometry per layer: [(own base va, bank base va, row bytes)] for every per-expert tensor
        self.geo = []
        for lc in ec.layers:
            g = [(r["va"], r["va"] + r["own"], r["row"]) for r in lc.rows.values()]
            for kind in SMALL:
                tt = getattr(lc.layer, kind, None)
                if isinstance(tt, torch.Tensor) and tt.dim() >= 1 and tt.shape[0] == ec.rows_total:
                    rb = tt[0].numel() * tt.element_size()
                    g.append((tt.data_ptr(), tt.data_ptr() + N_EXPERTS * rb, rb))
            self.geo.append(g)
        # #5 host pool: big rows (own va, bank va, row bytes) and small kinds (kind, row bytes) apart
        self.geo_big = [[(r["va"], r["va"] + r["own"], r["row"]) for r in lc.rows.values()] for lc in ec.layers]
        self.geo_small = [[(kind, tt[0].numel() * tt.element_size()) for kind in SMALL
                           for tt in [getattr(lc.layer, kind, None)]
                           if isinstance(tt, torch.Tensor) and tt.dim() >= 1 and tt.shape[0] == ec.rows_total]
                          for lc in ec.layers]
        self.d2h = torch.cuda.Stream()            # eviction copies back to host (exclusive pool)
        self.leaving: list[tuple] = []             # (event, [(l, e, slot, host row)]) D2H in flight
        self.leaving_set: set[tuple[int, int]] = set()
        self.revive: set[tuple[int, int]] = set()  # re-promoted while leaving: keep it in the bank
        # promotions waiting for a bank slot that a D2H eviction is freeing (kept resident in the
        # policy; copied the moment the slot frees, instead of being dropped)
        self.waiting: list[list[int]] = [[] for _ in range(L)]
        self.slot_of = [[-1] * N_EXPERTS for _ in range(L)]         # expert -> slot (-1 none)
        for l in range(L):
            for slot, e in enumerate(ec.slot_owner[l]):
                if e is not None:
                    self.slot_of[l][e] = slot
        self.stats = {"steps": 0, "decode_hits": 0, "decode_uses": 0, "promoted": 0, "evicted": 0, "skipped": 0,
                      "ms": 0.0}
        self.ph = {k: 0.0 for k in ("enqueue", "publish", "fold", "policy", "evict", "promote")}

    def _upload_map(self) -> torch.cuda.Event:
        ev0, i = self.mfree.pop(0)
        if ev0 is not None:
            ev0.synchronize()                      # 16 uploads behind: effectively never waits
        self.mbuf[i].copy_(self.phys_host)
        self.ec.phys_all.copy_(self.mbuf[i], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        self.mfree.append((ev, i))
        pool = self.ec.pool
        if pool is not None and pool.pending_free:
            pool.uploaded(ev)
        return ev

    def on_step(self, ntok: int) -> None:
        t0 = time.perf_counter()
        ec = self.ec
        if self.cfree:
            i = self.cfree.pop(0)
            self.cbuf[i].copy_(ec.load_all, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            pool = ec.pool
            hrow = pool.hrow.clone() if (pool is not None and pool.active) else None
            self.ring.append((ev, i, ntok, self.owner.clone(), hrow))
        else:
            self.stats["skipped"] += 1             # ring full: this step goes uncounted
        t1 = time.perf_counter(); self.ph["enqueue"] += t1 - t0
        changed = False
        pool = ec.pool if (ec.pool is not None and ec.pool.active) else None
        while self.inflight and self.inflight[0][0].query():          # publish finished copies
            done, moves = self.inflight.pop(0)
            for l, e, slot in moves:
                # the owner alone is not enough. e -> slot, evicted, f -> slot, evicted, e -> slot
                # again: the first copy's event must not publish while f's copy may still land there.
                if self.last_copy.get((l, slot)) is not done:
                    continue
                del self.last_copy[(l, slot)]
                if int(self.owner[l, slot]) == e:
                    self.phys_host[l, e, 0] = N_EXPERTS + slot
                    ec.where[(l, e)] = slot
                    changed = True
                    if pool is not None:
                        pool.after_publish(l, e)
        if pool is not None and self.leaving:
            changed = self._finish_leaving(pool) or changed
        t2 = time.perf_counter(); self.ph["publish"] += t2 - t1
        promote_all, evict_all = [], []
        tp = 0.0
        # A big (prefill) step is in flight: leave learning and promotion copies for later, so
        # they don't compete with its host reads on PCIe.
        while ntok <= self.prefill_tok and self.ring and self.ring[0][0].query():
            _, i, n, owner, hrow = self.ring.pop(0)
            cur = self.cbuf[i].to(torch.int64)
            self.cfree.append(i)
            if self.prev is not None:
                d = (cur - self.prev) % (1 << 32)
                if hrow is None:
                    logical = d[:, :N_EXPERTS].clone()
                else:                                     # #5: host row j holds expert hrow[l, j]
                    host = d[:, :N_EXPERTS]
                    logical = torch.zeros_like(host)
                    logical.scatter_add_(1, hrow.clamp(min=0), torch.where(hrow >= 0, host, torch.zeros_like(host)))
                sl = d[:, N_EXPERTS:]
                valid = owner >= 0
                logical.scatter_add_(1, owner.clamp(min=0), torch.where(valid, sl, torch.zeros_like(sl)))
                used = logical > 0
                if ec.trace is not None:                  # cache-mode trace: logical experts per step
                    ec.trace.append((n, [torch.nonzero(r).flatten().tolist() for r in used],
                                     [logical[l][used[l]].tolist() for l in range(self.L)]))
                if n <= self.prefill_tok:
                    self.stats["decode_hits"] += int(((sl > 0) & valid).sum())
                    self.stats["decode_uses"] += int(used.sum())
                    self.t += 1
                    tq = time.perf_counter()
                    pr, ev_ = self.pol.step(used, self.t)
                    tp += time.perf_counter() - tq
                    if pr.any():
                        promote_all += pr.nonzero().tolist()
                    if ev_.any():
                        evict_all += ev_.nonzero().tolist()
            self.prev = cur
        t3 = time.perf_counter(); self.ph["policy"] += tp; self.ph["fold"] += t3 - t2 - tp
        if evict_all or promote_all:
            evict_all, promote_all = self._net(evict_all, promote_all)
        if evict_all or promote_all:
            freed = []
            need_copy = []
            for l, e in evict_all:
                if pool is not None and e in self.waiting[l]:
                    self.waiting[l].remove(e)               # never got a slot: still on host
                    self.stats["evicted"] += 1
                    continue
                if pool is not None:
                    if (l, e) in self.leaving_set:          # was revived; let the eviction complete
                        self.revive.discard((l, e))
                        continue
                    if pool.host_of[l][e] < 0 and self.slot_of[l][e] >= 0 and \
                            int(self.phys_host[l, e, 0]) >= N_EXPERTS:
                        need_copy.append((l, e, self.slot_of[l][e]))   # D2H first; stays mapped
                        continue
                ec.where.pop((l, e), None)
                self.phys_host[l, e, 0] = pool.host_of[l][e] if pool is not None else e
                slot = self.slot_of[l][e]
                if slot >= 0:
                    self.slot_of[l][e] = -1
                    self.owner[l, slot] = -1
                    ec.slot_owner[l][slot] = None
                    freed.append((l, slot))
                self.stats["evicted"] += 1
            if need_copy:
                started = pool.evict_copy(self, need_copy)
                for l, e, _slot, _j in started:
                    self.leaving_set.add((l, e))
                for l, e, _slot in set(need_copy) - {(a, b, c) for a, b, c, _ in started}:
                    self.pol.res[l, e] = True              # no free host row: stays in the bank
            evt = self._upload_map()
            changed = False
            # Freed slots are reusable at once: every copy into a slot runs on the side stream,
            # which waits here for this upload (after it, no newly enqueued step reads the slot;
            # steps enqueued before it finish before the event). FIFO keeps later copies behind it.
            self.side.wait_event(evt)
            for l, slot in freed:
                self.free[l].append(slot)
            t4 = time.perf_counter(); self.ph["evict"] += t4 - t3
            moves = []
            for l, e in promote_all:
                if (l, e) in self.leaving_set:     # still in the bank, its copy-out is in flight
                    self.revive.add((l, e))
                    pool.stats["revived"] += 1
                    continue
                if not self.free[l]:
                    if pool is not None and len(self.waiting[l]) < self._leaving_in(l):
                        self.waiting[l].append(e)  # a slot frees when the D2H copy lands
                        continue
                    self.pol.res[l, e] = False     # no free slot yet: retried when used again
                    continue
                slot = self.free[l].pop()
                self.owner[l, slot] = e
                self.slot_of[l][e] = slot
                ec.slot_owner[l][slot] = e
                moves.append((l, e, slot))
            if moves:
                self._copy_in(moves, pool)
            self.ph["promote"] += time.perf_counter() - t4
        if changed:
            self._upload_map()
        self.stats["steps"] += 1
        self.stats["ms"] += (time.perf_counter() - t0) * 1000

    def _net(self, evict_all, promote_all):
        """Net moves of a tick. Several counted steps can land in one tick, and evictions run before
        promotions, so an expert that one step promotes and a later one evicts must not get a slot.
        Compare the policy's final state with what each touched expert holds or is queued for."""
        touched = list(dict.fromkeys(map(tuple, evict_all + promote_all)))
        if not touched:
            return [], []
        ls, es = zip(*touched)
        ev, pr = [], []
        for (l, e), want in zip(touched, self.pol.res[list(ls), list(es)].tolist()):
            leaving = (l, e) in self.leaving_set and (l, e) not in self.revive     # pool: copy-out in flight
            has = e in self.waiting[l] or (self.slot_of[l][e] >= 0 and not leaving)
            if has and not want:
                ev.append((l, e))
            elif want and not has:
                pr.append((l, e))
        return ev, pr

    def _copy_in(self, moves, pool) -> None:
        """Promotion copies host row -> bank slot on the side stream; published once done."""
        dsts, srcs, sizes = [], [], []
        for l, e, slot in moves:
            src_row = pool.host_of[l][e] if pool is not None else e
            for own, bank, rb in self.geo[l]:
                dsts.append(bank + slot * rb)
                srcs.append(own + src_row * rb)
                sizes.append(rb)
        memcpy_batch(dsts, srcs, sizes, self.side.cuda_stream)
        done = torch.cuda.Event()
        done.record(self.side)
        self.inflight.append((done, moves))
        for l, _e, slot in moves:
            self.last_copy[(l, slot)] = done
        self.stats["promoted"] += len(moves)

    def _leaving_in(self, l: int) -> int:
        return sum(1 for _, items in self.leaving for (ll, _e, _s, _j) in items if ll == l)

    def _finish_leaving(self, pool) -> bool:
        """D2H eviction copies that landed: point the map at the host row; the bank slot is
        reusable after this upload (side stream waits on it, as for ordinary evictions)."""
        ec = self.ec
        freed = []
        while self.leaving and self.leaving[0][0].query():
            _, items = self.leaving.pop(0)
            for l, e, slot, j in items:
                self.leaving_set.discard((l, e))
                pool.host_of[l][e] = j
                if (l, e) in self.revive:          # re-promoted meanwhile: now in both places
                    self.revive.discard((l, e))
                    continue
                self.phys_host[l, e, 0] = j
                ec.where.pop((l, e), None)
                if self.slot_of[l][e] == slot and int(self.owner[l, slot]) == e:
                    self.slot_of[l][e] = -1
                    self.owner[l, slot] = -1
                    ec.slot_owner[l][slot] = None
                    freed.append((l, slot))
                self.stats["evicted"] += 1
        if not freed:
            return False
        evt = self._upload_map()
        self.side.wait_event(evt)
        for l, slot in freed:
            self.free[l].append(slot)
        moves = []                                  # waiting promotions take the freed slots now
        for l in range(self.L):
            while self.waiting[l] and self.free[l]:
                e = self.waiting[l].pop(0)
                if not bool(self.pol.res[l, e]) or self.slot_of[l][e] >= 0:
                    continue
                slot = self.free[l].pop()
                self.owner[l, slot] = e
                self.slot_of[l][e] = slot
                ec.slot_owner[l][slot] = e
                moves.append((l, e, slot))
        if moves:
            self._copy_in(moves, pool)
            self.stats["waited"] = self.stats.get("waited", 0) + len(moves)
        return False

    def _publish_all(self) -> None:
        """Synchronise and settle everything in flight (promotions and D2H evictions)."""
        ec = self.ec
        torch.cuda.synchronize()
        for _, moves in self.inflight:
            for l, e, slot in moves:
                if int(self.owner[l, slot]) == e:
                    self.phys_host[l, e, 0] = N_EXPERTS + slot
                    ec.where[(l, e)] = slot
        self.inflight = []
        self.last_copy.clear()
        pool = ec.pool
        if pool is not None and pool.active and self.leaving:
            self._finish_leaving(pool)
            torch.cuda.synchronize()
            for _, moves in self.inflight:
                for l, e, slot in moves:
                    if int(self.owner[l, slot]) == e:
                        self.phys_host[l, e, 0] = N_EXPERTS + slot
                        ec.where[(l, e)] = slot
            self.inflight = []
            self.last_copy.clear()
        for l in range(self.L):
            for e in self.waiting[l]:
                if self.slot_of[l][e] < 0:
                    self.pol.res[l, e] = False
            self.waiting[l] = []
        self._upload_map()                       # what was just published must reach the device map
        torch.cuda.synchronize()

    def resize(self, n_new: int) -> dict:
        """Live resize under the running engine (#4). Shrinking keeps each layer's best experts (by
        the policy's decayed use) and compacts them into the remaining slots; growing hands the
        new slots to the policy. Runs between steps; synchronises the device so no step or copy
        still touches a page that is unmapped."""
        ec = self.ec
        t = time.time()
        n_old = ec.active
        n_new = max(0, min(int(n_new), ec.slots))
        out = {"from": n_old, "to": n_new}
        if n_new == n_old:
            return {**out, "s": 0.0}
        if n_new > n_old:
            for b in ec.banks:
                b.resize(n_new, ec.dev)
            torch.cuda.synchronize()
            for l in range(self.L):
                self.free[l] += list(range(n_old, n_new))
            self.pol.slots = n_new
            ec.active = n_new
            return {**out, "gib": round(ec.bank_bytes(n_new) / 2**30, 2), "s": round(time.time() - t, 3)}
        # shrink: everything in flight finishes first, then publish what it copied
        self._publish_all()
        pool = ec.pool if (ec.pool is not None and ec.pool.active) else None
        if pool is not None:
            for l in range(self.L):
                owned = [(int(self.owner[l, s]), s) for s in range(n_old) if int(self.owner[l, s]) >= 0]
                drop = len(owned) - n_new
                lack = sum(1 for e, _ in owned if pool.host_of[l][e] < 0)
                if drop > 0 and min(drop, lack) > len(pool.host_free[l]):
                    return {**out, "refused": True,
                            "why": f"host pool: layer {l} needs {min(drop, lack)} free host rows, has "
                                   f"{len(pool.host_free[l])}; raise PAPE_EXPERT_CACHE_HOST_ROWS / set_host_rows first"}
        evicted = moved = 0
        dsts, srcs, sizes = [], [], []
        for l in range(self.L):
            owned = [(int(self.owner[l, s]), s) for s in range(n_old) if int(self.owner[l, s]) >= 0]
            owned.sort(key=lambda es: -float(self.pol.crf[l, es[0]]))
            keep, drop = owned[:n_new], owned[n_new:]
            for e, slot in drop:
                self._evict_one(l, e, slot)
                evicted += 1
            low_free = sorted(s for s in range(n_new) if int(self.owner[l, s]) < 0)
            for e, slot in keep:
                if slot < n_new:
                    continue
                dst = low_free.pop(0)
                for own, bank, rb in self.geo[l]:
                    dsts.append(bank + dst * rb)
                    srcs.append(bank + slot * rb)
                    sizes.append(rb)
                self.owner[l, slot] = -1
                self.owner[l, dst] = e
                self.slot_of[l][e] = dst
                ec.slot_owner[l][slot] = None
                ec.slot_owner[l][dst] = e
                if int(self.phys_host[l, e, 0]) == N_EXPERTS + slot:
                    self.phys_host[l, e, 0] = N_EXPERTS + dst
                    ec.where[(l, e)] = dst
                moved += 1
            self.free[l] = [s for s in range(n_new) if int(self.owner[l, s]) < 0]
        if dsts:
            # Bank -> bank, ordered before the map upload. cuMemcpyBatchAsync refuses the legacy
            # default stream (vLLM's current stream here), so it runs on the side stream between
            # two events.
            before = torch.cuda.Event()
            before.record()
            self.side.wait_event(before)
            memcpy_batch(dsts, srcs, sizes, self.side.cuda_stream)
            after = torch.cuda.Event()
            after.record(self.side)
            torch.cuda.current_stream().wait_event(after)
        self.pol.slots = n_new
        self._upload_map()
        torch.cuda.synchronize()
        for b in ec.banks:
            b.resize(n_new, ec.dev)
        torch.cuda.synchronize()
        ec.active = n_new
        return {**out, "evicted": evicted, "compacted": moved, "gib": round(ec.bank_bytes(n_new) / 2**30, 2),
                "s": round(time.time() - t, 3)}

    def _evict_one(self, l: int, e: int, slot: int) -> None:
        ec = self.ec
        pool = ec.pool if (ec.pool is not None and ec.pool.active) else None
        if pool is not None:
            if not pool.evict_sync(self, l, e, slot):
                raise RuntimeError(f"host pool: no free host row in layer {l}")   # resize checked first
            self.phys_host[l, e, 0] = pool.host_of[l][e]
        else:
            self.phys_host[l, e, 0] = e
        self.owner[l, slot] = -1
        self.slot_of[l][e] = -1
        ec.slot_owner[l][slot] = None
        ec.where.pop((l, e), None)
        self.pol.res[l, e] = False
        self.stats["evicted"] += 1

    def check(self) -> dict:
        """Invariants between the engine's bookkeeping, the cache's and the device map (tests)."""
        ec = self.ec
        bad = []
        dev_map = ec.phys_all.cpu()
        for l in range(self.L):
            for slot in range(ec.slots):
                e = int(self.owner[l, slot])
                if e < 0:
                    if ec.slot_owner[l][slot] is not None:
                        bad.append(("slot_owner set for a free slot", l, slot))
                    continue
                if slot >= ec.active:
                    bad.append(("owned slot beyond active", l, slot, e))
                if self.slot_of[l][e] != slot or ec.slot_owner[l][slot] != e:
                    bad.append(("owner/slot_of/slot_owner disagree", l, slot, e))
                if not bool(self.pol.res[l, e]) and (l, e) not in self.leaving_set:
                    bad.append(("owned but not resident in the policy", l, e))
            pool_on = ec.pool is not None and ec.pool.active
            for e in range(N_EXPERTS):
                ph = int(self.phys_host[l, e, 0])
                if pool_on and ph < N_EXPERTS:
                    continue                       # host rows: HostPool.check
                if ph != e and (ph < N_EXPERTS or self.owner[l, ph - N_EXPERTS] != e):
                    bad.append(("map points at a slot the expert doesn't own", l, e, ph))
                if bool(self.pol.res[l, e]) and self.slot_of[l][e] < 0 and e not in self.waiting[l]:
                    bad.append(("resident in the policy without a slot", l, e))
            fr = self.free[l]
            if len(set(fr)) != len(fr) or any(s >= ec.active or int(self.owner[l, s]) >= 0 for s in fr):
                bad.append(("bad free list", l))
            if len(fr) + int((self.owner[l, :ec.active] >= 0).sum()) != ec.active:
                bad.append(("free + owned != active", l))
        if not torch.equal(dev_map, self.phys_host):
            bad.append(("device map != host mirror (pending upload?)",))
        if ec.pool is not None:
            bad += ec.pool.check(self)
        return {"ok": not bad, "violations": len(bad), "examples": bad[:5]}

    def status(self) -> dict:
        s = dict(self.stats)
        s["hit_rate"] = round(s["decode_hits"] / max(1, s["decode_uses"]), 4)
        s["host_ms_per_step"] = round(s.pop("ms") / max(1, s["steps"]), 3)
        s["policy"], s["budget"] = self.policy_name, self.budget
        s["phase_ms"] = {k: round(v * 1000 / max(1, s["steps"]), 3) for k, v in self.ph.items()}
        if self.ec.pool is not None:
            s["host_pool"] = {**self.ec.pool.status(), "leaving": sum(len(i) for _, i in self.leaving)}
        return s


class Stager:
    """Prefill staging: for big eager steps (more tokens than any CUDA graph), each MoE layer reads
    its non-cached experts from a GPU staging buffer instead of over PCIe tile by tile.

    Compact (#17): a buffer holds `cap` expert rows (PAPE_EXPERT_CACHE_STAGE_ROWS: a number, or
    "auto" = the experts the bank can't hold, 256 - active slots). Layer l's non-bank experts are
    packed into its staging rows 0..k (big rows by one batched copy, the small per-expert scales by
    an index copy) and a per-layer prefill map points each at its packed row; experts beyond `cap`
    stay on their host rows (zero-copy over PCIe, as without staging).

    PAPE_EXPERT_CACHE_STAGE_BUFS (default 2) physical buffers alternate between layers. With 2,
    layer l+1's copy overlaps layer l's compute; with 1 (half the memory) it waits for layer l.
    The compute stream waits for a layer's copy before its experts run. CUDA-graph steps and graph
    capture never take this path."""

    def __init__(self, ec: "ExpertCache"):
        self.ec = ec
        self.min_tok = int(os.environ.get("PAPE_EXPERT_CACHE_STAGE_MIN", "512"))
        self.nbuf = max(1, min(2, int(os.environ.get("PAPE_EXPERT_CACHE_STAGE_BUFS", "2"))))
        self.rows_cfg = os.environ.get("PAPE_EXPERT_CACHE_STAGE_ROWS", "256")
        self.cap = 0
        self.size: dict[str, int] = {}         # mapped bytes per tensor kind (page-rounded)
        self.active = False
        self.bufs: list[dict] = []
        self.stream = None
        self.free_ev: list = [None] * self.nbuf
        self.ready: dict[int, torch.cuda.Event] = {}
        self.stats = {"steps": 0, "layers": 0, "copied_experts": 0, "overflow_experts": 0}
        L = len(ec.layers)
        self.pf_host = torch.zeros(L, N_EXPERTS, 1, dtype=torch.int64).pin_memory()
        self.idx_host = torch.zeros(L, N_EXPERTS, dtype=torch.int64).pin_memory()
        self.pf_dev = torch.zeros(L, N_EXPERTS, 1, dtype=torch.int64, device="cuda")
        self.idx_dev = torch.zeros(L, N_EXPERTS, dtype=torch.int64, device="cuda")
        self.h2d_ev: list = [None] * L          # last upload from pf_host[l] / idx_host[l]
        for l, lc in enumerate(ec.layers):
            lc.runner._forward_impl = self._wrap(l, lc.runner._forward_impl)

    def _cap(self) -> int:
        if self.rows_cfg == "auto":                 # enable() runs before the bank is resized
            target = int(os.environ.get("PAPE_EXPERT_CACHE_ACTIVE", self.ec.slots))
            return max(32, N_EXPERTS - max(self.ec.active, target))
        return max(1, min(N_EXPERTS, int(self.rows_cfg)))

    def bytes(self, cap: int | None = None) -> int:
        """GPU bytes the staging buffers take (at `cap` rows, default the active size)."""
        if cap is None and not self.active:
            return 0
        cap = self.cap if cap is None else cap
        return self.nbuf * sum(_round(cap * r["row"], self.ec.gran) for r in self.ec.layers[0].rows.values())

    def _pages(self, n: dict | None = None):
        for lc in self.ec.layers:
            for k, r in lc.rows.items():
                for off in range(0, r["own"] if n is None else n[k], self.ec.gran):
                    yield r["stage_va"] + off

    def map_dummy(self, n: dict | None = None) -> None:
        drv = _drv()
        for p in self._pages(n):
            drv.map(p, self.ec.gran, self.ec.dummy)
        for lc in self.ec.layers:
            for r in lc.rows.values():
                drv.set_access(r["stage_va"], r["own"], self.ec.dev)

    def enable(self, on: bool) -> None:
        if on == self.active:
            return
        drv = _drv()
        torch.cuda.synchronize()
        if on:
            self.cap = self._cap()
            self.size = {k: _round(self.cap * r["row"], self.ec.gran) for k, r in self.ec.layers[0].rows.items()}
            for p in self._pages(self.size):    # dummy pages out where the buffers go
                drv.unmap(p, self.ec.gran)
            self.bufs = [{k: drv.create(n, self.ec.dev) for k, n in self.size.items()} for _ in range(self.nbuf)]
            for l, lc in enumerate(self.ec.layers):
                for k, r in lc.rows.items():
                    drv.map(r["stage_va"], self.size[k], self.bufs[l % self.nbuf][k])
                    drv.set_access(r["stage_va"], self.size[k], self.ec.dev)
            self.stream = torch.cuda.Stream()
            self.free_ev, self.ready = [None] * self.nbuf, {}
        else:
            for lc in self.ec.layers:           # whole-buffer mappings out
                for k, r in lc.rows.items():
                    drv.unmap(r["stage_va"], self.size[k])
            for b in self.bufs:
                for h in b.values():
                    drv.release(h)
            self.bufs = []
            self.map_dummy(self.size)
        self.active = on

    def _issue(self, l: int) -> None:
        """Pack layer l's non-bank experts into its staging rows on the stage stream."""
        ec = self.ec
        if l in self.ready or l >= len(ec.layers):
            return
        eng = ec.engine
        if eng is not None:
            rows = eng.phys_host[l, :, 0].tolist()
        else:
            rows = [N_EXPERTS + ec.where[(l, e)] if (l, e) in ec.where else e for e in range(N_EXPERTS)]
        uncached = [e for e in range(N_EXPERTS) if rows[e] < N_EXPERTS]
        staged = uncached[:self.cap]
        src = [rows[e] for e in staged]                  # host rows (the expert id unless #5 pool)
        base = N_EXPERTS + ec.slots
        for k, e in enumerate(staged):
            rows[e] = base + k
        n = len(staged)
        if self.h2d_ev[l] is not None:
            self.h2d_ev[l].synchronize()                 # a step ago: effectively never waits
        self.pf_host[l, :, 0] = torch.tensor(rows, dtype=torch.int64)
        if n:
            self.idx_host[l, :n] = torch.tensor(src, dtype=torch.int64)
        fe = self.free_ev[l % self.nbuf]
        if fe is not None:
            self.stream.wait_event(fe)
        dsts, srcs, sizes = [], [], []
        for r in ec.layers[l].rows.values():
            i = 0
            while i < n:                                 # coalesce runs of consecutive rows
                j = i
                while j + 1 < n and src[j + 1] == src[j] + 1:
                    j += 1
                dsts.append(r["stage_va"] + i * r["row"])
                srcs.append(r["va"] + src[i] * r["row"])
                sizes.append((j - i + 1) * r["row"])
                i = j + 1
        with torch.cuda.stream(self.stream):
            self.pf_dev[l].copy_(self.pf_host[l], non_blocking=True)
            if n:
                memcpy_batch(dsts, srcs, sizes, self.stream.cuda_stream)
                idx = self.idx_dev[l, :n]
                idx.copy_(self.idx_host[l, :n], non_blocking=True)
                layer = ec.layers[l].layer
                for kind in SMALL:                       # per-expert scales follow the packing
                    t = getattr(layer, kind, None)
                    if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] == ec.rows_total:
                        t.data[base:base + n].copy_(t.data.index_select(0, idx))
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self.ready[l] = ev
        self.h2d_ev[l] = ev
        self.stats["copied_experts"] += n
        self.stats["overflow_experts"] += len(uncached) - n

    def _wrap(self, l, orig):
        def impl(hidden_states, router_logits, *args, **kwargs):
            if (not self.active or hidden_states.shape[0] < self.min_tok
                    or torch.cuda.is_current_stream_capturing()):
                return orig(hidden_states, router_logits, *args, **kwargs)
            cur = torch.cuda.current_stream()
            if l == 0:
                self.ready = {}
                self.stats["steps"] += 1
            self._issue(l)
            if self.nbuf > 1:
                self._issue(l + 1)      # other buffer (layer l-1's, finished): overlaps this layer
            cur.wait_event(self.ready.pop(l))
            st = self.ec.layers[l].runner.router.eplb_state
            dec = st.logical_to_physical_map
            st.logical_to_physical_map = self.pf_dev[l]
            try:
                out = orig(hidden_states, router_logits, *args, **kwargs)
            finally:
                st.logical_to_physical_map = dec
            ev = torch.cuda.Event()
            ev.record(cur)
            self.free_ev[l % self.nbuf] = ev
            if self.nbuf == 1:
                self._issue(l + 1)      # one buffer: waits for this layer, then refills it
            self.stats["layers"] += 1
            return out
        return impl
