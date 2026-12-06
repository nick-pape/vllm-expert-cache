"""vLLM general plugin (entry point `vllm.general_plugins: pape = pape_vllm_ext.plugin:register`).

With PAPE_EXPERT_CACHE_SLOTS=B set, rebuilds Qwen4's MoE expert tensors for the expert cache right
after the worker loads the model, before KV cache allocation and CUDA graph capture.

GPUs smaller than the model (#9): with vLLM's offloader on (`--cpu-offload-gb N
--cpu-offload-params experts`), the target model's NVFP4 expert tensors are created straight in
the layout's host rows as each layer is constructed (the MTP draft's experts stay on the GPU), the
layout adopts them, and the worker starts in cache mode (PAPE_EXPERT_CACHE_BOOT_PROFILE, default
"cache" in that case; "none" to start offloaded).

Marlin WNA16 experts (Ampere/Ada, docs/MARLIN.md) have no load-time path: the model loads on the
GPU as usual and, with PAPE_EXPERT_CACHE_BOOT_PROFILE=cache (or offloaded), build() moves the
experts into host rows. Don't pass --cpu-offload-params for them. Under WSL2 also set
VLLM_WSL2_ENABLE_PIN_MEMORY=1 (vLLM's own switch; pinned memory works there)."""
import logging
import os

log = logging.getLogger("pape.plugin")


def register() -> None:
    slots = int(os.environ.get("PAPE_EXPERT_CACHE_SLOTS", "0") or 0)
    if slots <= 0:
        return
    try:
        from vllm.v1.worker.gpu_worker import Worker
    except Exception:          # the API server process imports less; only the worker matters
        return
    if getattr(Worker.load_model, "_pape", False):
        return
    orig = Worker.load_model

    def load_model(self, *args, **kwargs):
        from pape_vllm_ext.expert_cache import BASELINE, BORN, ExpertCache
        try:
            # GPU memory held before vLLM's weights (desktop, other apps, our CUDA context): the
            # reference for PAPE_GPU_BUDGET_MIB (vLLM's own use = in use now - this). Since our CUDA
            # context already exists here (~900 MiB under WSL2), the budget doesn't count it; to
            # ring-fence a card that drives a desktop, PAPE_GPU_KEEP_FREE_MIB (device-wide) is simpler.
            import torch
            free, total = torch.cuda.mem_get_info()
            BASELINE["used"] = total - free
            log.warning("pape plugin: GPU baseline before load: %d MiB in use of %d MiB",
                        (total - free) >> 20, total >> 20)
        except Exception as e:  # the budget is optional; never block the boot over it
            log.warning("pape plugin: no GPU baseline (%r): PAPE_GPU_BUDGET_MIB will be ignored", e)
        orig(self, *args, **kwargs)
        born = bool(BORN)
        ec = ExpertCache(slots)
        ec.build(self.model_runner.get_model())
        host_rows = ec.rows_where == "host"         # born on host (NVFP4) or moved at build (Marlin)
        if born and ec.layers and getattr(ec.backend, "tactics", False):
            # Experts live in host RAM from boot (small GPUs): choose the MoE tactics that are
            # fastest for host-resident weights on this machine, before CUDA graph capture (#1).
            try:
                from pape_vllm_ext import tactics
                tactics.auto_pin(ec.layers[0].layer)
            except Exception as e:  # never block the boot over tactic tuning
                log.warning("pape plugin: automatic tactic pinning failed (%r); keeping the tuned tactics", e)
        boot = os.environ.get("PAPE_EXPERT_CACHE_BOOT_PROFILE", "cache" if born else "none")
        if boot == "cache" and host_rows:
            ec.boot_cache()
        elif boot == "cache":
            log.warning("pape plugin: boot profile 'cache' but the experts are on the GPU "
                        "(backend %s): staying in 'full'", getattr(ec.backend, "name", None))

    load_model._pape = True
    Worker.load_model = load_model
    _patch_offloader(slots)
    try:
        from pape_vllm_ext import tactics
        tactics.install()
    except Exception as e:  # never block vLLM over a tactic table
        log.warning("pape plugin: tactic pinning unavailable (%r)", e)

    orig_exec = Worker.execute_model

    def execute_model(self, scheduler_output, *args, **kwargs):
        out = orig_exec(self, scheduler_output, *args, **kwargs)
        from pape_vllm_ext.expert_cache import ExpertCache
        ec = ExpertCache._instance
        if ec is not None:
            ec.on_step(int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0))
        return out

    Worker.execute_model = execute_model
    log.warning("pape plugin: expert cache layout enabled (%d slots)", slots)


def _patch_offloader(slots: int) -> None:
    """Create the target model's NVFP4 expert tensors straight in host rows when vLLM's UVA
    offloader runs (#9). Everything else goes through the offloader unchanged, except the MTP
    draft model's (non-NVFP4) experts, which stay on the GPU."""
    try:
        from vllm.model_executor.offloader.uva import UVAOffloader
    except Exception:
        return
    if getattr(UVAOffloader._maybe_offload_to_cpu, "_pape", False):
        return
    orig = UVAOffloader._maybe_offload_to_cpu
    stage = os.environ.get("PAPE_EXPERT_CACHE_STAGE", "0") == "1"
    keep_draft = os.environ.get("PAPE_EXPERT_CACHE_KEEP_DRAFT_EXPERTS_ON_GPU", "1") == "1"

    def offload(self, module, prefix=""):
        from pape_vllm_ext.expert_cache import BIG, born_on_host
        keep: set[str] = set()                               # full names the offloader must skip
        for mname, sub in module.named_modules():
            qm = getattr(sub, "quant_method", None)
            if not hasattr(sub, "w13_weight") or qm is None:
                continue
            qname = type(qm).__name__
            if qname == "ModelOptNvFp4FusedMoE" and sub.w13_weight.shape[0] == 256:
                for kind in BIG:
                    p = getattr(sub, kind, None)
                    if p is None or getattr(p, "_vllm_is_uva_offloaded", False) or p.device.type != "cuda":
                        continue
                    full = f"{prefix}{mname}.{kind}" if mname else f"{prefix}{kind}"
                    if not self.targets(full):
                        continue
                    p.data = born_on_host(p.data, slots, stage)
                    p._vllm_is_uva_offloaded = True          # the offloader skips it from here on
                    self.cpu_offload_bytes += p.data.numel() * p.data.element_size()
            elif keep_draft and "Fp4" not in qname:
                for pname, _ in sub.named_parameters(recurse=False):   # e.g. the MTP draft's BF16 experts
                    keep.add(f"{prefix}{mname}.{pname}" if mname else f"{prefix}{pname}")
        if not keep:
            return orig(self, module, prefix)
        targets = self.targets
        self.targets = lambda name: targets(name) and name not in keep
        try:
            return orig(self, module, prefix)
        finally:
            del self.targets                                 # back to the class method

    offload._pape = True
    UVAOffloader._maybe_offload_to_cpu = offload
    # Installed unconditionally, but it only acts when vLLM's offloader runs (--cpu-offload-params
    # experts) on NVFP4 experts; Marlin WNA16 experts move to host rows at build() instead.
    log.warning("pape plugin: UVA offloader hook installed (NVFP4 experts go straight to host rows "
                "if --cpu-offload-params experts is set; otherwise it does nothing)")
