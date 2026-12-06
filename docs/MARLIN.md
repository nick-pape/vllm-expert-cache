# Marlin (WNA16) backend: the expert cache on Ampere / Ada

**Status: runs.** Measured on an RTX 3090 (Docker Desktop / WSL2, PCIe Gen3 x8) on 2026-12-06 in
four cache-mode configs (262k and 512k context, MTP on and off): correct answers in every config,
96-99% hit rates. Numbers and the recommended setup: [ONBOARDING-RTX-3090.md](ONBOARDING-RTX-3090.md).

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

## Ring-fencing the card (`PAPE_GPU_KEEP_FREE_MIB`)

On a card that also drives a desktop, "the bank takes all free memory" starves Windows: WDDM then
pages GPU memory out to system RAM and everything (vLLM included) slows to PCIe speed, with no error.
So the bank is sized at the first engine step (after KV allocation, graph capture and warm-up) to
leave room:

- **`PAPE_GPU_KEEP_FREE_MIB`** (recommended): device memory left free after the bank. Device-wide,
  so it covers everything: the desktop, other apps and vLLM's own CUDA context. The bank gets
  `free - max(BOOT_RESERVE, KEEP_FREE)`. Prefill peaks dip ~150 MiB below it. On the 3090, 1536 MiB
  free plus the ~0.5 GiB desktop leaves Windows ~2 GiB; measured card peaks 22.4-22.7 of 24 GiB.
- `PAPE_GPU_BUDGET_MIB` (kept): a cap on vLLM's own use, estimated as `in use now - baseline`, where
  the plugin takes the baseline when the worker starts loading the model. That baseline already
  includes the worker's **CUDA context (~900 MiB under WSL2)**, so the budget doesn't count it and the
  card ends up ~0.9 GiB fuller than the number suggests (first 3090 run: budget 22528 MiB, card peak
  22.74 GiB, i.e. ~1.3 GiB free instead of ~2). Per-process GPU memory isn't reported under WSL2,
  hence the device-wide estimate; growth by other apps after boot counts against vLLM.

Both can be set; the smaller bank wins.

## Knobs for the 3090 (tools/launch_3090_marlin.sh)

| env | value | why |
|---|---|---|
| `PAPE_EXPERT_CACHE_SLOTS` | 256 | VA reserved per layer for the bank: up to every expert (VA only, costs nothing) |
| `PAPE_EXPERT_CACHE_ACTIVE` | 256 | upper bound; the ring-fence decides the real size |
| `PAPE_EXPERT_CACHE_BOOT_PROFILE` | cache | move experts to host at build, back the bank on the first step |
| `PAPE_GPU_KEEP_FREE_MIB` | 1536 | ring-fence: ~2 GiB left for Windows with the desktop |
| `PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB` | 768 | transient prefill activations (KEEP_FREE is larger, so it decides) |
| `VLLM_WSL2_ENABLE_PIN_MEMORY` | 1 | vLLM's own switch: under WSL2 it otherwise disables pinned memory |

## What the 3090 runs verified, and what is still open

Verified (2026-12-06, vLLM `0.1.dev26393+gf247de72b`):

1. **Marlin reads host-backed rows correctly.** Misses are zero-copy reads of HOST_NUMA pages mapped
   at a device VA. Quality checks (arithmetic, a tool call, a thinking-mode question) passed in all
   four cache configs, as in the all-resident runs. (No token-level comparison was run.)
2. **`global_num_experts` override.** Bank rows (>= 256) are used: hit rates of 96.2-99.4% with
   correct output, which couldn't happen if the alignment step dropped them.
3. **Host RAM.** 15.47 GiB of experts pinned inside a 32 GB Docker Desktop VM, with 10-11 GiB still
   available under load (`free -g`).
4. **MTP draft experts stay on the GPU.** The layout reports `layers: 40, copied: 160` with MTP on
   (the 40 target MoE layers x 4 tensors), and free memory after the build is ~616 MiB lower with
   MTP on than off (18,254 vs 18,870 MiB): the drafter's weights stay resident as loaded.
5. **The ring-fence.** `PAPE_GPU_KEEP_FREE_MIB=1536`: card peaks 22.42-22.63 GiB, no WDDM spill.

Still open:

1. **Prefill block size.** With up to 512 rows, the M-block-size heuristic in `fused_marlin_moe`
   (`M*topk/E`) picks smaller blocks for big prefill steps (48 instead of 64 at 2048 tokens).
   Cache-mode prefill measured 3.1-3.6k t/s on long prompts; the effect wasn't isolated.
2. **Link speed.** 6.6 GB/s measured (Gen3 x8: a second card shares the lanes); ~12-13 GB/s
   expected at x16, i.e. each miss ~0.23 ms -> ~0.12 ms. Not yet measured at x16.
3. **Prefill staging** (`PAPE_EXPERT_CACHE_STAGE=1`) is untested on this path; left off.
4. **Live bank resize** (`set_bank_slots` / `ec_resize`) wasn't exercised on Marlin.

## Host-memory probe (Docker Desktop, RTX 3090, 2026-12-06)

| | |
|---|---|
| `cudaHostAlloc` (torch pin_memory) | 16 GiB ok; H2D 6.6 GB/s; SM zero-copy read 6.6 GB/s |
| `cuMemCreate(HOST_NUMA)` mapped at a device VA | works: SM read/write, 6.6 GB/s; remap device <-> host pages at the same VA ok |
| vLLM `is_pin_memory_available()` | False under WSL2 unless `VLLM_WSL2_ENABLE_PIN_MEMORY=1` |
