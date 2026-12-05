"""The worker extension class vLLM loads (--worker-extension-cls pape_vllm_ext.extension.PapeExtension).

With the expert-cache layout (PAPE_EXPERT_CACHE_SLOTS set), set_expert_profile / expert_offload_status
drive it (profiles full | offloaded | cache); without it they are #209's whole-segment offload."""
import time

import torch

from pape_vllm_ext.expert_cache import ExpertCache, ExpertCacheExtension
from pape_vllm_ext.expert_offload import ExpertOffloadExtension


class PapeExtension(ExpertOffloadExtension, ExpertCacheExtension):

    def set_expert_profile(self, profile: str) -> dict:
        ec = ExpertCache._instance
        if ec is None:
            return ExpertOffloadExtension.set_expert_profile(self, profile)
        torch.cuda.empty_cache()                      # cached-but-free blocks count as free here
        free, _ = torch.cuda.mem_get_info(ec.dev)
        need = sum(r["own"] for lc in ec.layers for r in lc.rows.values()
                   if not (r["alias"] and r["alias"].get("pinned_gpu"))) if profile == "full" and ec.rows_where == "host" else 0
        # what the switch frees before it restores: the bank and the staging buffers
        st = ec.stager
        freed = ec.bank_bytes(ec.active) + (2 * sum(r["own"] for r in ec.layers[0].rows.values()) if st and st.active else 0)
        if need and free + freed < need + 512 * 2**20:
            return {**self.expert_offload_status(), "refused": True,
                    "why": f"needs {need >> 20} MiB, {(free + freed) >> 20} MiB available"}
        r = ec.set_profile(profile)
        return {**self.expert_offload_status(), "last": r}

    def expert_offload_status(self) -> dict:
        ec = ExpertCache._instance
        if ec is None:
            return ExpertOffloadExtension.expert_offload_status(self)
        st = {"state": "gpu" if ec.rows_where == "gpu" else "host", "profile": ec.profile,
              "bank_slots": ec.active, "bank_gib": round(ec.bank_bytes(ec.active) / 2**30, 2)}
        if ec.engine is not None:
            st["engine"] = ec.engine.status()
        return st
