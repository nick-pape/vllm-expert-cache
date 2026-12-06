# pape_vllm_ext

See the [top-level README](../README.md) for the expert cache; this file documents the simpler
whole-segment offload (`expert_offload.py`), which is also the fallback when the cache layout
is off.

## Original notes

Mounted read-only into the pinned upstream vLLM image (`../../docker-compose.yml`, service
`vllm`, `PYTHONPATH=/ext`); no fork, no image build.

## expert_offload.py (#208)

`--worker-extension-cls pape_vllm_ext.expert_offload.ExpertOffloadExtension` adds these methods
to vLLM's GPU worker, called by vram-lease over `POST /collective_rpc` (needs
`VLLM_SERVER_DEV_MODE=1`) between `POST /pause?mode=keep&clear_cache=false` and `POST /resume`:

| Method | What it does |
|---|---|
| `expert_offload_status()` | `{"state": "gpu" \| "host" \| "moving", ...}` |
| `set_expert_profile(profile)` | `"full"` or `"offloaded"`; moves only the difference |
| `offload_experts(layers="all")` | moves the MoE expert segments to pinned host memory (HOST_NUMA) mapped at the same virtual addresses; `layers=N` moves only the first N MoE layers |
| `restore_experts()` | moves them back; refuses cleanly (stays on host) if the GPU lacks room |

How: `--enable-sleep-mode` makes vLLM allocate weights through `CuMemAllocator`, one CUDA VMM
mapping per segment. Each expert-only segment is copied to new memory, unmapped and remapped at
its old address, so kernels, CUDA graphs and torch.compile output keep the same pointers and the
GPU reads the experts zero-copy over PCIe. Segments shared with non-expert tensors (13 x 20 MiB,
holding a layer's shared expert) stay on the GPU.

Measured on Qwen4-35B-A3B NVFP4 (2026-12-05): 147 segments, 16.7 GiB; offload 3.6-4.4 s,
restore 1.5-1.7 s; no CUDA graph recapture over 24 switches; 4 streams in flight across a switch
completed. Experts on host: ~38 t/s alone, ~70 t/s total at 4-8 streams, prefill ~1.2k t/s
(normal: 175 / 890 / 10.9k).

Next (#208 v2): a dynamically sized expert cache (hot experts resident, budget set at runtime).
