# Onboarding: RTX 5070 Ti (16 GB)

How to run Qwen4-35B-A3B NVFP4 on an RTX 5070 Ti with this extension, and what to expect.
Everything measured in this repo comes from an RTX Pro 4500 (32 GB); numbers for the 5070 Ti
below are **estimates** derived from those measurements and are marked as such.

> **Status: needs [#9](https://github.com/nick-pape/vllm-expert-cache/issues/9) first.**
> Today the extension loads every expert onto the GPU and only then moves them to host RAM.
> The full model (~23.6 GiB) doesn't fit in 16 GB, so on a 5070 Ti the experts must go
> straight to host RAM at load time and be adopted into the cache layout from there. Until #9
> lands, use the "without the extension" config at the end (vLLM's own offloader).

## The model

**[local-inference-lab/Qwen4-35B-A3B-NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4)**
(ModelOpt mixed precision: NVFP4 experts, FP8/MXFP8 attention and DeltaNet; ~23.6 GiB of
weights, 16.7 GiB of it experts). This is the checkpoint every number in this repo was measured
with (revision `2dcbb0bfb2aa`). Other NVFP4 quants of the same model should work if they are
ModelOpt NVFP4 on the FlashInfer CUTLASS MoE backend; the layout code is tied to that format.

```bash
huggingface-cli download local-inference-lab/Qwen4-35B-A3B-NVFP4 --revision 2dcbb0bfb2aa \
  --local-dir /path/to/models/Qwen4-35B-A3B-NVFP4
```

## The card

| | RTX 5070 Ti | RTX Pro 4500 (where everything was measured) |
|---|---|---|
| chip | GB203 (Blackwell, sm_120) | GB203 (Blackwell, sm_120) |
| CUDA cores | 8,960 | 10,496 |
| memory | **16 GB** GDDR7, 256-bit | 32 GB GDDR7, 256-bit |
| bandwidth | 896 GB/s | 896 GB/s |
| host link | PCIe 5.0 x16 | PCIe 5.0 card, measured on a Gen4 x16 slot (26.7 GB/s) |

Same chip and memory bandwidth, so GPU-resident decode should be close (compute ~85%). Two
differences matter for the cache:

- **16 GB**: the experts (16.7 GiB) can never all be on the GPU. Cache mode is the *normal*
  mode here, not a lend-out mode.
- **PCIe 5.0**: on a Gen5 x16 slot (CPU-attached, not chipset-attached) host reads should run
  around **2x** what we measured on Gen4, so every cache miss costs about half as much. Check
  with `nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.current --format=csv` under
  load (idle cards report a lower link generation).

## Host requirements

| | |
|---|---|
| RAM | **64 GB minimum, 96 GB comfortable**: 16.7 GiB pinned experts + Qwen4's n-gram (Engram/PLE) table (~32 GB of shared memory) + OS. With less RAM, run the n-gram table from disk (`--engram-config '{"disk_offload": true}'`, measured −10% to −16% decode). |
| Docker | `--ipc=host` (shared memory) and `memlock` unlimited (pinned memory) |
| CPU | not on the hot path (no CPU expert compute), any recent desktop CPU |
| display | if the card also drives a monitor, budget 0.3-1 GB for it below |

## GPU memory budget

What lives on the GPU in cache mode (from the measured boot with experts in host RAM, see
docs/EXPERIMENTS.md §1 and §8):

| | GiB |
|---|---|
| non-expert weights (attention, shared experts, embeddings) + MTP draft head | 7.4 |
| KV cache, NVFP4: 64k / 128k / 262k tokens | 0.85 / 1.3 / 2.1 |
| CUDA graphs, activations, FlashInfer workspace (`--max-num-batched-tokens 1024`) | ~1.5 |
| prefill staging buffers (optional) | 0.84 |
| **expert bank** (40 layers x 1.6875 MiB per slot) | 2.1 per 32 slots |

With ~15.5 GiB usable (no display):

| context | staging | bank left | slots/layer | simulated hit rate* |
|---|---|---|---|---|
| 128k | off | ~5.3 GiB | **64** (4.2 GiB, keep ~1 GiB spare) | ~83% |
| 128k | on | ~4.4 GiB | 64 is tight; 56 safer | ~80% |
| 64k | off | ~5.7 GiB | 80 | ~87% |
| 262k | off | ~4.5 GiB | 56-64 | ~80-83% |
| 128k, MTP off (−1.8 GiB) | off | ~7.1 GiB | 96 | ~91% |

\* ClassLRU on our 57k-step household trace (docs/EXPERIMENTS.md §5); live runs land ~5 points
lower today (issue #2).

**MTP vs bank** is the main trade on this card: the MTP draft head (~1.8 GiB with its BF16
experts) is worth ~27 more bank slots. Start with MTP on; try off with a bigger bank if your load
is mostly single-stream.

## Suggested config (after #9)

```bash
docker run --gpus all --ipc=host --ulimit memlock=-1 \
  -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/ext \
  -e PAPE_EXPERT_CACHE_SLOTS=64 \
  -e PAPE_EXPERT_CACHE_ACTIVE=64 \
  -e PAPE_EXPERT_CACHE_POLICY=classlru -e PAPE_EXPERT_CACHE_BUDGET=2 \
  -e PAPE_EXPERT_CACHE_STAGE=0 \
  -e PAPE_EXPERT_CACHE_BOOT_PROFILE=cache \
  -v /path/to/vllm-expert-cache:/ext:ro -v /path/to/models:/models:ro \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/Qwen4-35B-A3B-NVFP4 --served-model-name qwen4 \
  --max-model-len 131072 --kv-cache-dtype nvfp4 --kv-cache-memory=1400000000 \
  --cpu-offload-gb 20 --cpu-offload-params experts \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' \
  --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,6,8]}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enable-sleep-mode --worker-extension-cls pape_vllm_ext.extension.PapeExtension
```

Why each choice:

- `--cpu-offload-params experts` loads the experts straight into pinned host RAM, so the load
  never needs 23.6 GiB on the GPU; #9 makes the extension adopt them into its layout
  (`PAPE_EXPERT_CACHE_BOOT_PROFILE=cache` = start in cache mode, no `full` profile on this card).
- `SLOTS=64` (320 kernel rows) also stays close to the row count where FlashInfer still picks the
  fast tactic for host-resident weights (fast at 288, slow at 352, issue #1). Measure 32 vs 64.
- `--max-num-seqs 4`, `--max-num-batched-tokens 1024`, capture sizes up to 8 (= 4 sequences x
  (1 + 1 MTP token)): smaller activation and graph memory than our 8-sequence setup. Capture
  sizes must cover `max-num-seqs x (1 + MTP tokens)`, or steps fall back to eager at ~1/4 speed.
- `--kv-cache-memory` explicit (bytes) instead of `--gpu-memory-utilization`: the bank is
  allocated after vLLM's own sizing, so leave it the room.
- Staging off by default (it costs 0.84 GiB = ~13 slots); turn it on if long prompts matter
  more than decode (prefill ~3x faster in our runs).
- Use the FlashInfer CUTLASS MoE backend (the default here). Reports for sm_120 describe garbage
  output from other NVFP4 MoE backends.

## First boot checklist

1. `curl localhost:8000/health`, then `POST /collective_rpc {"method":"expert_offload_status"}`:
   profile `cache`, `bank_slots` 64.
2. Ask a few fixed questions and compare with known answers (greedy outputs differ run to run
   with MTP + batching; check correctness, not identical text).
3. `nvidia-smi`: used memory should leave ~1 GiB spare. If not, lower `PAPE_EXPERT_CACHE_ACTIVE`
   (live: `ec_resize`) or the KV cache.
4. Run your usual load for a few minutes, then read the engine stats (`hit_rate`,
   `host_ms_per_step`). Record a trace (`ec_trace start` ... `ec_trace /path.pkl`) and run
   `tools/cache_sim.py` on it to see what other bank sizes would give.

## Expected performance (estimates)

From our 80-slot measurements (121 t/s single stream, 280 at 4 streams, ~100 t/s mixed
sessions, Gen4 link), scaled for ~85% compute, a 64-slot bank and the link:

| | Gen4 x16 slot | Gen5 x16 slot |
|---|---|---|
| single stream | ~85-105 t/s | ~100-125 t/s |
| 4 streams total | ~200-240 t/s | ~240-290 t/s |
| prefill (staging on) | ~3k t/s | ~4-5k t/s |

These are guesses until someone measures; please open an issue with real numbers.

## Without the extension (works today)

vLLM's built-in offloader alone (all experts in host RAM, no cache): drop the `PAPE_*` variables
and `--worker-extension-cls`, keep `--cpu-offload-gb 20 --cpu-offload-params experts`. We
measured 38 t/s single stream, ~70 t/s total at 4+ streams and ~1.2k t/s prefill on a Gen4
link (docs/EXPERIMENTS.md §1); a Gen5 link should roughly double that.
