"""The worker extension class vLLM loads (--worker-extension-cls pape_vllm_ext.extension.PapeExtension)."""
from pape_vllm_ext.expert_cache import ExpertCacheExtension
from pape_vllm_ext.expert_offload import ExpertOffloadExtension


class PapeExtension(ExpertOffloadExtension, ExpertCacheExtension):
    pass
