"""Move Qwen4's MoE expert weights between GPU memory and pinned host memory at the SAME virtual
addresses, inside the running vLLM (#208).

vLLM's sleep-mode allocator (CuMemAllocator) gives every weight segment its own CUDA VMM mapping.
We swap the physical backing of the expert segments: device pages <-> HOST_NUMA pages, mapped at
the original address. Kernels, CUDA graphs and torch.compile output keep the same pointers; the
GPU then reads the experts zero-copy over PCIe (measured 26.7-26.8 GB/s on the RTX Pro 4500,
TMA included). Phase 0 results: #208.

Loaded with `--worker-extension-cls pape_vllm_ext.expert_offload.ExpertOffloadExtension`
(needs --enable-sleep-mode for the allocator); called between engine steps over
POST /collective_rpc (VLLM_SERVER_DEV_MODE=1). Pause the engine first
(POST /pause?mode=keep), resume after (POST /resume): vram-lease does that.

Methods (collective_rpc passes string args only):
  expert_offload_status()          -> dict   state, profile, bytes on host
  set_expert_profile(profile)      -> dict   "full" | "offloaded"; moves only the difference
  offload_experts(layers="all")    -> dict   "all" or N: the first N MoE layers' experts on host
  restore_experts()                -> dict   all back to the GPU
A move that needs GPU memory refuses cleanly (changing nothing) if the card lacks room.
"""
from __future__ import annotations

import bisect
import ctypes
import logging
import time

import torch

log = logging.getLogger("pape.expert_offload")

EXPERT_LEAVES = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
RESTORE_MARGIN = 512 * 2**20     # keep this much GPU memory free after a restore
# How many MoE layers (from the first) keep their experts on the host. Partial profiles wait for
# the dynamically sized expert cache (#208 v2), which picks hot experts instead of whole layers.
PROFILES = {"full": "0", "offloaded": "all"}


def _is_expert(name: str) -> bool:
    return ".experts." in f".{name}" and name.rsplit(".", 1)[-1] in EXPERT_LEAVES


def _layer_of(name: str) -> int:
    parts = name.split(".")
    i = parts.index("layers")
    return int(parts[i + 1])


def _driver():
    from vllm.utils.vmm_driver import get_vmm_driver
    return get_vmm_driver()


def _cu():
    from cuda.bindings import driver
    return driver


def _check(res):
    err = res[0] if isinstance(res, tuple) else res
    cu = _cu()
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None


def _create_host(size: int) -> int:
    """A pinned host allocation (HOST_NUMA node 0) usable with cuMemMap at a device VA."""
    cu = _cu()
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    prop.location.id = 0
    return int(_check(cu.cuMemCreate(size, prop, 0)))


def _copy(dst: int, src: int, size: int) -> None:
    cu = _cu()
    _check(cu.cuMemcpy(cu.CUdeviceptr(dst), cu.CUdeviceptr(src), size))


class ExpertOffloadExtension:
    """Methods added to vLLM's GPU worker (no overrides: names are prefixed)."""

    # ---- bookkeeping -----------------------------------------------------------------------
    def _eo(self) -> dict:
        st = getattr(self, "_pape_eo", None)
        if st is None:
            st = {"state": "gpu", "segments": {}, "last": None}
            self._pape_eo = st
        return st

    def _eo_segments(self, layers: str) -> tuple[list[tuple[int, int, int, int]], dict]:
        """Expert-only allocator segments: [(va, size, handle_slot, layer)], plus a summary."""
        from vllm.device_allocator.cumem import CuMemAllocator
        alloc = CuMemAllocator.get_instance()
        segs = sorted((int(p), int(d.handle[1]), int(d.handle[3])) for p, d in alloc.pointer_to_data.items()
                      if str(d.tag) == "weights")
        starts = [s[0] for s in segs]

        def seg_of(ptr: int):
            i = bisect.bisect_right(starts, ptr) - 1
            return i if i >= 0 and ptr < segs[i][0] + segs[i][1] else None

        model = self.model_runner.get_model()
        tensors = [(n, t.data_ptr(), t.numel() * t.element_size()) for n, t in
                   list(model.named_parameters()) + list(model.named_buffers()) if t.is_cuda and t.numel()]
        members: dict[int, list[str]] = {}
        for n, p, _ in tensors:
            i = seg_of(p)
            if i is not None:
                members.setdefault(i, []).append(n)
        expert_layers = sorted({_layer_of(n) for n, _, _ in tensors if _is_expert(n)})
        if layers in ("all", "", None):
            chosen = set(expert_layers)
        else:
            chosen = set(expert_layers[: max(0, min(int(layers), len(expert_layers)))])
        picked, shared = {}, 0
        for n, p, sz in tensors:
            if not _is_expert(n) or _layer_of(n) not in chosen:
                continue
            i = seg_of(p)
            if i is None or p + sz > segs[i][0] + segs[i][1]:
                continue
            if any(not _is_expert(m) for m in members[i]):
                shared += 1          # shares a segment with e.g. the shared expert: stays on GPU
                continue
            picked[i] = (segs[i][0], segs[i][1], segs[i][2], _layer_of(n))
        out = sorted(picked.values())
        return out, {"layers": len(chosen), "segments": len(out), "bytes": sum(s[1] for s in out),
                     "skipped_shared": shared}

    def _eo_swap(self, va: int, size: int, slot: int, new_handle: int) -> int:
        """Copy the segment's data into new_handle's memory, then map it at va. Returns the old handle."""
        drv = _driver()
        staging = drv.reserve(size)
        try:
            drv.map(staging, size, new_handle)
            drv.set_access(staging, size, torch.cuda.current_device())
            _copy(staging, va, size)
            torch.cuda.synchronize()
            drv.unmap(staging, size)
        finally:
            drv.free_reserved(staging, size)
        old = ctypes.c_uint64.from_address(slot).value
        drv.unmap(va, size)
        drv.map(va, size, new_handle)
        drv.set_access(va, size, torch.cuda.current_device())
        ctypes.c_uint64.from_address(slot).value = new_handle   # the allocator frees this one later
        return old

    def _eo_move(self, target: list[tuple[int, int, int, int]]) -> dict:
        """Make exactly the segments in `target` live on the host: offload the missing ones,
        restore the rest. Refuses (changing nothing) if the restores don't fit on the GPU."""
        st = self._eo()
        drv = _driver()
        dev = torch.cuda.current_device()
        drv.ensure_context(dev)
        torch.cuda.synchronize()
        want = {va: (size, slot, layer) for va, size, slot, layer in target}
        to_host = [va for va in want if va not in st["segments"]]
        to_gpu = [va for va in st["segments"] if va not in want]
        need = sum(st["segments"][va]["size"] for va in to_gpu)
        free, _ = torch.cuda.mem_get_info(dev)
        if to_gpu and free < need + RESTORE_MARGIN:
            st["last"] = {"op": "move", "refused": f"needs {need >> 20} MiB + margin, {free >> 20} MiB free"}
            return {**self.expert_offload_status(), "refused": True}
        t0 = time.time()
        st["state"] = "moving"
        moved = 0
        try:
            for va in to_host:
                size, slot, layer = want[va]
                host = _create_host(size)
                try:
                    old = self._eo_swap(va, size, slot, host)
                except Exception:
                    drv.release(host)
                    raise
                drv.release(old)                       # device pages freed
                st["segments"][va] = {"size": size, "slot": slot, "layer": layer}
                moved += 1
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            for va in to_gpu:
                s = st["segments"][va]
                device = drv.create(s["size"], dev)
                try:
                    old = self._eo_swap(va, s["size"], s["slot"], device)
                except Exception:
                    drv.release(device)
                    raise
                drv.release(old)                       # host pages freed
                del st["segments"][va]
                moved += 1
        except Exception as e:
            st["last"] = {"op": "move", "error": repr(e), "segments_moved": moved}
            log.exception("expert move failed after %d segments", moved)
            raise
        finally:
            st["state"] = "host" if st["segments"] else "gpu"
        torch.cuda.synchronize()
        st["last"] = {"op": "move", "s": round(time.time() - t0, 2), "to_host": len(to_host), "to_gpu": len(to_gpu)}
        log.warning("experts: %d segments to host, %d to GPU in %.2f s; %.2f GiB on host", len(to_host),
                    len(to_gpu), time.time() - t0, sum(x["size"] for x in st["segments"].values()) / 2**30)
        return self.expert_offload_status()

    # ---- public methods (collective_rpc) -----------------------------------------------------
    def expert_offload_status(self) -> dict:
        st = self._eo()
        return {"state": st["state"], "profile": st.get("profile", "full"), "segments_on_host": len(st["segments"]),
                "bytes_on_host": sum(s["size"] for s in st["segments"].values()), "last": st["last"]}

    def set_expert_profile(self, profile: str) -> dict:
        """"full" (all experts on the GPU) or "offloaded" (all on the host)."""
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {sorted(PROFILES)}")
        layers = PROFILES[profile]
        target, _ = self._eo_segments(layers) if layers != "0" else ([], {})
        res = self._eo_move(target)
        if not res.get("refused"):
            self._eo()["profile"] = profile
        return {**res, "profile": self._eo().get("profile", "full")}

    def offload_experts(self, layers: str = "all") -> dict:
        return self._eo_move(self._eo_segments(layers)[0])

    def restore_experts(self) -> dict:
        res = self._eo_move([])
        if not res.get("refused"):
            self._eo()["profile"] = "full"
        return res
