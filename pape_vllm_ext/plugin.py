"""vLLM general plugin (entry point `vllm.general_plugins: pape = pape_vllm_ext.plugin:register`).

With PAPE_EXPERT_CACHE_SLOTS=B set, rebuilds Qwen4's MoE expert tensors for the expert cache right
after the worker loads the model, before KV cache allocation and CUDA graph capture."""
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
        orig(self, *args, **kwargs)
        from pape_vllm_ext.expert_cache import ExpertCache
        ExpertCache(slots).build(self.model_runner.get_model())

    load_model._pape = True
    Worker.load_model = load_model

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
