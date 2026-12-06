# Marlin (WNA16) backend: the expert cache on Ampere / Ada

**Status: drafted, not yet run.** Code on branch `marlin-backend`; nothing here is measured yet
except the host-memory probe at the bottom.

The original extension only knows ModelOpt NVFP4 experts on FlashInfer's CUTLASS MoE kernel, which
needs Blackwell. On Ampere (RTX 3090, sm_86) and Ada, vLLM runs INT4 checkpoints on its **Marlin**
MoE kernel. This backend lets the same layout, bank, engine and staging work there. Target model:
[ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound)
(compressed-tensors `pack-quantized`, INT4 symmetric, group 128; its MTP layer's experts are group
32 and stay on the GPU).

## Why it pays on a 3090

Everything except the routed experts is INT4 too, so very little has to stay on the GPU:

| | |
|---|---|
| routed experts, 40 layers x 256 | **15.5 GiB** (1.547 MiB each, below) -> host RAM |
| everything else (attention, DeltaNet, shared experts, embeddings, MTP) | ~3.6-4.2 GiB |
| one bank slot per layer, all 40 layers | **61.9 MiB** (32 slots = 1.93 GiB) |

All-resident, the model already runs at ~135 t/s (MTP) on a 3090, but 200k context only fits with
MTP off and the desktop starved of VRAM. In cache mode the KV cache can be sized first (262k, 500k)
and the bank takes whatever the GPU budget leaves.

## Tensors

After `CompressedTensorsWNA16MoEMethod.process_weights_after_loading` (Marlin backend:
`_process_weights_marlin`: transpose to K-first, `gptq_marlin_moe_repack`,
`marlin_moe_permute_scales`), every expert tensor keeps the expert dim first and contiguous:

| tensor (BIG: VMM rows) | shape (Qwen4-35B-A3B: K=2048, N=512, g=128) | per expert | 256 experts |
|---|---|---|---|
| `w13_weight_packed` | int32 [E, K/16, 2N*2] = [E, 128, 2048] | 1 MiB | 256 MiB |
| `w2_weight_packed` | int32 [E, N/16, K*2] = [E, 32, 4096] | 512 KiB | 128 MiB |
| `w13_weight_scale` | bf16 [E, K/g, 2N] = [E, 16, 1024] | 32 KiB | 8 MiB |
| `w2_weight_scale` | bf16 [E, N/g, K] = [E, 4, 2048] | 16 KiB | 4 MiB |
| **total** | | **1.547 MiB** | 396 MiB/layer |

All four own-row ranges are multiples of the 2 MiB VMM granularity (the layout asserts it).

SMALL (per-expert tensors copied with `place()`): **none**. Symmetric INT4 has no zero points,
global scales, input scales or biases. Layers that have zero points or biases (asymmetric / AWQ
style) are refused by `MarlinWNA16Backend.matches` and left untouched.

`w13_weight` / `w2_weight` on the layer are plain aliases of the packed params (the modular kernel
reads those names); the rebuild re-points them at the new tensors.

## What differs from the NVFP4 path

| | NVFP4 (FlashInfer CUTLASS) | Marlin WNA16 |
|---|---|---|
| BIG kinds | `w13_weight`, `w2_weight`, two block scales | `w13_weight_packed`, `w2_weight_packed`, two group scales |
| SMALL kinds | `*_scale_2`, `*_input_scale` | none |
| kernel rebuild | `_build_moe_kernel` re-runs FlashInfer's post-processing: the fused `scale_2` values must be copied back, per-expert alphas padded | `_setup_kernel` only builds kernel + quant config from the current tensors: nothing to undo |
| expert count the kernel sees | FlashInfer takes it from the weight shape | **`layer.global_num_experts` must be raised to the row count**: `fused_marlin_moe` aligns tokens with `moe_align_block_size(topk_ids, ..., global_num_experts, ignore_invalid_experts=True)`, so bank/staging rows >= 256 would be **silently dropped**. The router keeps its own count (256 logical experts). |
| tactic pinning (`tactics.py`) | yes (FlashInfer autotuner) | no (no autotuner) |
| experts into host RAM | at load, through vLLM's UVA offloader (`--cpu-offload-params experts`, "born on host") | **at build()**: load on the GPU as usual, then move each layer's experts into host rows (`PAPE_EXPERT_CACHE_BOOT_PROFILE=cache`). The WNA16 post-processing allocates new tensors (transpose, repack), so a born-on-host tensor would come back on the GPU anyway. Needs the whole model to fit on the GPU once at load (~19.7 GiB on a 24 GB card: it does). Don't pass `--cpu-offload-params`. |
| sleep-mode allocator | prod uses `--enable-sleep-mode` (expert segments are aliased, not copied) | not needed: host rows are created and copied per tensor; `torch.cuda.empty_cache()` after every layer |

## GPU budget (`PAPE_GPU_BUDGET_MIB`)

On a card that also drives a desktop, "the bank takes all free memory" starves Windows: WDDM then
pages GPU memory out to system RAM and everything (vLLM included) slows to PCIe speed. So the bank
can be capped by a budget for vLLM's own use:

- the plugin records the GPU memory in use when the worker starts loading the model (the desktop,
  other apps, this process's CUDA context) as the baseline;
- at the first engine step (after KV allocation, graph capture and warm-up), vLLM's use is estimated
  as `in use now - baseline`, and the bank gets `PAPE_GPU_BUDGET_MIB - that - BOOT_RESERVE`
  (also never more than `free - BOOT_RESERVE`, as before).

Per-process GPU memory isn't reported under WSL2, hence the device-wide estimate. If another app
grows its GPU use between boot and the first step, it is counted against vLLM (conservative).

## Knobs for the 3090 (tools/launch_3090_marlin.sh)

| env | value | why |
|---|---|---|
| `PAPE_EXPERT_CACHE_SLOTS` | 256 | VA reserved per layer for the bank: up to every expert (VA only, costs nothing) |
| `PAPE_EXPERT_CACHE_ACTIVE` | 256 | upper bound; the budget decides the real size |
| `PAPE_EXPERT_CACHE_BOOT_PROFILE` | cache | move experts to host at build, back the bank on the first step |
| `PAPE_GPU_BUDGET_MIB` | 22528 | vLLM <= 22 GiB, ~2 GiB left for Windows |
| `PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB` | 768 | transient prefill activations inside the budget |
| `VLLM_WSL2_ENABLE_PIN_MEMORY` | 1 | vLLM's own switch: under WSL2 it otherwise disables pinned memory |

## Risks / unverified

1. **Marlin reading host-backed rows.** Misses are zero-copy reads of HOST_NUMA pages mapped at a
   device VA. Plain SM loads from such memory work here (probe below); Marlin's `cp.async` loads
   are expected to behave the same but haven't been run.
2. **`global_num_experts` override.** Checked by reading vLLM `0.1.dev26393+gf247de72b`
   (`RoutedExperts.global_num_experts` is a plain attribute read at each `apply`; the router holds
   its own copy). Nothing else found that sizes buffers from it on the single-GPU, no-EP path. With
   512 rows the M-block-size heuristic in `fused_marlin_moe` (`M*topk/E`) picks smaller blocks for
   big prefill steps (48 instead of 64 at 2048 tokens): possibly a little slower prefill.
3. **Host RAM.** 15.5 GiB of pinned HOST_NUMA memory in a Docker Desktop VM (32-36 GB): the probe
   allocated 14 GiB of HOST_NUMA with 16 GiB of cudaHostAlloc still held (~30 GiB total), so it
   should fit, but pinned memory can't be swapped and the n-gram table's page cache competes.
4. **Link speed.** 6.6 GB/s measured (Gen3 x8: a second card shares the lanes); ~12-13 GB/s at x16.
   Each miss is ~0.23 ms at x8. The bank must be large and the hit rate high; MTP touches ~1.7x the
   experts per step.
5. **Prefill staging** (`PAPE_EXPERT_CACHE_STAGE=1`) is untested on this path; left off.
6. **MTP draft experts** (group 32, in the drafter model) are not part of `get_model()` and stay on
   the GPU as loaded.

## Host-memory probe (Docker Desktop, RTX 3090, 2026-12-06)

| | |
|---|---|
| `cudaHostAlloc` (torch pin_memory) | 16 GiB ok; H2D 6.6 GB/s; SM zero-copy read 6.6 GB/s |
| `cuMemCreate(HOST_NUMA)` mapped at a device VA | works: SM read/write, 6.6 GB/s; remap device <-> host pages at the same VA ok |
| vLLM `is_pin_memory_available()` | False under WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1` |
