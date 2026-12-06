# Onboarding: RTX 5070 Ti (16 GB)

How to run Qwen4-35B-A3B NVFP4 on an RTX 5070 Ti with this extension, and what to expect.
Everything measured in this repo comes from an RTX Pro 4500 (32 GB); numbers for the 5070 Ti
below are **estimates** derived from those measurements and are marked as such.

## Blockers: read this first

| | status | what it means for you |
|---|---|---|
| **[#9](https://github.com/nick-pape/vllm-expert-cache/issues/9): boot straight into cache mode** | **open, blocking** | The extension loads every expert onto the GPU before moving them to host RAM; the model is ~23.6 GiB, so **with the extension enabled it runs out of memory at load on a 16 GB card**. `PAPE_EXPERT_CACHE_BOOT_PROFILE` in the config below is part of #9 and does nothing yet. |
| untested on 16 GB | open | Nothing here has been run on a 5070 Ti; every 5070 Ti number is an estimate from a 32 GB card of the same chip. |
| [#1](https://github.com/nick-pape/vllm-expert-cache/issues/1): slower kernel tactic for misses with a big bank | open, not blocking | Costs some speed on cache misses; affects the estimates, not whether it runs. |

**What works today:** vLLM's built-in expert offloader, no extension: see
[Start here today](#start-here-today-no-extension) below. Expect ~30-35 t/s single stream on a
Gen4 slot with the n-gram table on disk (38 t/s measured on our Gen4 card with it in RAM). The
extension's cache (~2.5-3x that, estimated) needs #9.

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

## Priorities for this setup

1. **Single-stream speed**: one person chatting / one agent at a time. Concurrency, context
   length and prefill speed come second.
2. **Low system RAM**: keep what has to live in host RAM small.

Everything below is tuned for that; the [tradeoffs](#tradeoffs) section shows what to turn if your
priorities differ.

## Host requirements

| | |
|---|---|
| RAM | **~32 GB workable, 48 GB comfortable**: 16.7 GiB of pinned experts + the vLLM process (~3 GB) + OS. Qwen4's n-gram (Engram/PLE) table (~32 GB) is read from **disk** in this config (it would otherwise sit in RAM). Pinned memory can't be swapped: don't size RAM below ~24 GB. |
| disk | the model (~42.5 GB) on an NVMe SSD; the n-gram table is read from it at run time |
| Docker | `--ipc=host` (shared memory) and `memlock` unlimited (pinned memory) |
| CPU | not on the hot path (no CPU expert compute), any recent desktop CPU |
| display | if the card also drives a monitor, subtract 0.3-1 GB from the GPU budget below |

## GPU memory budget

What lives on the GPU in cache mode (from the measured boot with experts in host RAM, see
docs/EXPERIMENTS.md §1 and §8):

| | GiB |
|---|---|
| non-expert weights (attention, shared experts, embeddings) + MTP draft head | 7.4 |
| KV cache, NVFP4: 32k / 64k / 128k / 262k tokens | 0.65 / 0.85 / 1.3 / 2.1 |
| CUDA graphs, activations, FlashInfer workspace (1-2 sequences, 512-token chunks) | ~1.0-1.2 |
| prefill staging buffers (optional) | 0.84 |
| **expert bank** (40 layers x 1.6875 MiB per slot) | 2.1 per 32 slots |

With ~15.5 GiB usable, 64k context, staging off: ~6 GiB left -> **80 slots/layer (5.3 GiB)** with
~0.7 GiB spare. ClassLRU hit rate at 80 slots on our trace: ~87% simulated, ~82% live today.

## Suggested config (after #9)

```bash
docker run --gpus all --ipc=host --ulimit memlock=-1 \
  -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/ext \
  -e PAPE_EXPERT_CACHE_SLOTS=96 \
  -e PAPE_EXPERT_CACHE_ACTIVE=80 \
  -e PAPE_EXPERT_CACHE_POLICY=classlru -e PAPE_EXPERT_CACHE_BUDGET=2 \
  -e PAPE_EXPERT_CACHE_STAGE=0 \
  -e PAPE_EXPERT_CACHE_BOOT_PROFILE=cache \
  -v /path/to/vllm-expert-cache:/ext:ro -v /path/to/models:/models:ro \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/Qwen4-35B-A3B-NVFP4 --served-model-name qwen4 \
  --max-model-len 65536 --kv-cache-dtype nvfp4 --kv-cache-memory=920000000 \
  --engram-config '{"disk_offload": true}' \
  --cpu-offload-gb 20 --cpu-offload-params experts \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' \
  --max-num-seqs 2 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enable-sleep-mode --worker-extension-cls pape_vllm_ext.extension.PapeExtension
```

Why each choice:

- **`--cpu-offload-params experts`** loads the experts straight into pinned host RAM, so the load
  never needs 23.6 GiB on the GPU; #9 makes the extension adopt them into its layout (and drop
  vLLM's copy, so host RAM holds them once). `PAPE_EXPERT_CACHE_BOOT_PROFILE=cache` starts in
  cache mode; there is no `full` profile on this card.
- **Bank 80 slots** (`SLOTS=96` reserved so it can grow live with `ec_resize`): the biggest bank
  that fits with ~0.7 GiB spare. Bank size is the main single-stream lever (our static test:
  32 -> 64 -> 96 slots took one stream from 56 -> 71 -> 114 t/s).
- **MTP on**: MTP is the other big single-stream lever. It costs ~1.8 GiB (~27 slots) and makes
  each step touch ~1.7x the experts, but drafts a token per step. Measure both ways (tradeoffs).
- **64k context, 2 sequences, 512-token chunks, graphs up to 4 tokens** (= 2 sequences x (1 + 1
  MTP token)): the smallest KV, activations and graph memory that still leave room for a second
  request; every GiB saved here is ~15 more bank slots. Capture sizes must cover
  `max-num-seqs x (1 + MTP tokens)`, or steps fall back to eager at ~1/4 speed.
- **n-gram table on disk** (`--engram-config '{"disk_offload": true}'`): saves ~32 GB of RAM; we
  measured −10% to −16% decode for it. The OS page cache keeps the hot rows in free RAM anyway.
- **Staging off**: prefill isn't the priority, and the 0.84 GiB buys ~13 bank slots.
- **`--kv-cache-memory`** explicit (bytes) instead of `--gpu-memory-utilization`: the bank is
  allocated after vLLM's own sizing, so leave it the room.
- **FlashInfer CUTLASS MoE backend** (the default here). Reports for sm_120 describe garbage
  output from other NVFP4 MoE backends.

## How to: change the suggested config

Each recipe starts from the suggested config above and lists the changes in order of payoff.
GPU memory is one budget: anything that takes GPU memory (context, staging, concurrency) comes
out of the expert bank, and 32 bank slots = 2.1 GiB. After a change, check `nvidia-smi` leaves
~0.5-1 GiB spare, and lower `PAPE_EXPERT_CACHE_ACTIVE` (or `ec_resize` live) if it doesn't.

### Lower system RAM

1. **n-gram table on disk** (already in the suggested config): `--engram-config '{"disk_offload": true}'`.
   Saves ~32 GB; costs 10-16% decode. Put the model on a fast NVMe SSD.
2. **Don't hold the experts twice**: with #9 the extension adopts vLLM's offloaded experts and
   drops vLLM's copy. Without that, host RAM holds 2 x 16.7 GiB.
3. **Fewer sequences**: `--max-num-seqs 1` trims the vLLM process a little (small, ~hundreds of MB).
4. Floor today: the 16.7 GiB of experts stay pinned in RAM even when cached on the GPU. Issue
   #5 (host RAM holds only experts *not* in the bank) would cut that by the bank's size (~5 GiB
   at 80 slots).
5. Don't size RAM below ~24 GB: pinned memory can't be swapped, and the OS needs room.

### Increase single-stream speed (tokens/s for one request)

1. **Bigger expert bank** (the main lever): free GPU memory elsewhere and raise
   `PAPE_EXPERT_CACHE_ACTIVE` (and `PAPE_EXPERT_CACHE_SLOTS` if you go past 96):
   - shorter context: 64k -> 32k frees ~0.2 GiB (~3 slots);
   - `--max-num-seqs 1` with `cudagraph_capture_sizes [1,2]`: ~0.2-0.3 GiB (~4 slots);
   - no display on the card: 0.3-1 GB (~5-15 slots).
2. **MTP on vs off**: on (default) drafts a token per step; off frees ~1.8 GiB = ~27 more slots
   (80 -> ~107) and each step touches fewer experts. Measure both on your load; on our card MTP
   was the bigger win, but our bank was larger.
3. **n-gram table in RAM** (drop `--engram-config`): +10-16%, costs ~32 GB RAM.
4. **Faster PCIe**: a CPU-attached Gen5 x16 slot roughly doubles the speed of every cache miss.
5. **Keep the hit rate up**: `PAPE_EXPERT_CACHE_BUDGET=2` (1 costs ~1 point); ClassLRU policy.
6. Watch issue #1: with fewer kernel rows (`SLOTS=32`, 288 rows) FlashInfer keeps a faster tactic
   for misses, but the bank is then tiny. Only worth it if your hit rate is low.

### Increase context length

KV cache (NVFP4) costs ~6.8 MiB per 1k tokens (+~0.4 GiB fixed): 1 GiB ~ 150k tokens.

1. Raise `--max-model-len` and `--kv-cache-memory` together (bytes; e.g. 128k ~ 1.4e9,
   262k ~ 2.3e9), and lower `PAPE_EXPERT_CACHE_ACTIVE` by the same amount: 128k costs ~7 slots,
   262k ~19 slots.
2. Turning **MTP off** pays for ~260k more tokens of KV with no bank loss.
3. Fewer sequences don't shrink the KV pool (it's shared), but `--max-num-seqs 1` lets one request
   use all of it.
4. Qwen4 is natively 1M-context; past ~262k the bank gets small enough that decode drops
   noticeably. Measure.

### Increase prefill speed (long prompts)

1. **Staging on**: `PAPE_EXPERT_CACHE_STAGE=1` (`PAPE_EXPERT_CACHE_STAGE_MIN=512`): ~3x faster
   prefill (1.2k -> 3.7k t/s on our card); costs 0.84 GiB (~13 slots).
2. **Bigger chunks**: `--max-num-batched-tokens 1024` or `2048` (fewer, larger steps; 2048 adds a
   fixed 512 MiB scratch): another ~13 slots at 2048.
3. **Bigger bank**: cached experts skip PCIe during prefill too.
4. **Faster PCIe**: Gen5 x16 roughly doubles staging copies and misses.
5. **Prefix caching** (on by default): repeated system prompts and conversation history are
   not re-read at all, which matters more than raw prefill speed for chat and agents.

## Tradeoffs

The sliders, roughly in order of impact. "Slots" = bank slots per layer (32 slots = 2.1 GiB).

| slider | this config | turn it to | you gain | you pay |
|---|---|---|---|---|
| **MTP** (`--speculative-config`) | on | off | ~1.8 GiB -> ~27 more slots (80 -> ~107), fewer experts per step (no draft verification) | the drafted token per step; MTP gave the bigger single-stream win on our card, but with a smaller bank it's worth measuring |
| **n-gram table** (`--engram-config`) | on disk | in RAM (drop the flag) | +10-16% decode | ~32 GB more system RAM |
| **context** (`--max-model-len`, `--kv-cache-memory`) | 64k | 128k / 262k | longer conversations | 0.45 / 1.25 GiB -> ~7 / ~19 fewer slots (1 GiB of KV ~ 150k tokens) |
| **concurrency** (`--max-num-seqs`, capture sizes) | 2 | 4 (sizes `[1,2,3,4,6,8]`) | more requests at once (decode scales with batching) | ~0.3-0.5 GiB more activations/graphs; misses grow with the union of experts per step |
| **prefill staging** (`PAPE_EXPERT_CACHE_STAGE`) | off | on | ~3x faster long-prompt prefill | 0.84 GiB -> ~13 fewer slots |
| **chunk size** (`--max-num-batched-tokens`) | 512 | 1024-2048 | faster prefill | more activation memory (2048 adds a fixed 512 MiB scratch) |
| **bank vs kernel tactic** (`SLOTS`) | 96 rows reserved (352 kernel rows) | 32 (288 rows) | FlashInfer keeps its fast host-read tactic (issue #1) | a much smaller bank; only worth it until #1 is fixed, if misses dominate |
| **promotion budget** (`PAPE_EXPERT_CACHE_BUDGET`) | 2 | 1 | fewer PCIe copies | ~1 point of hit rate |
| **PCIe slot** | — | a CPU-attached Gen5 x16 slot | ~2x faster misses | — |

How to measure a change: run your normal load for a few minutes and read `expert_offload_status`
(hit rate, engine ms/step), or record a trace (`ec_trace`) and replay it through
`tools/cache_sim.py --slots 64,80,96,107` to see what each bank size would give.

## First boot checklist

1. `curl localhost:8000/health`, then `POST /collective_rpc {"method":"expert_offload_status"}`:
   profile `cache`, `bank_slots` 80.
2. Ask a few fixed questions and compare with known answers (greedy outputs differ run to run
   with MTP + batching; check correctness, not identical text).
3. `nvidia-smi`: used memory should leave ~1 GiB spare. If not, lower `PAPE_EXPERT_CACHE_ACTIVE`
   (live: `ec_resize`) or the KV cache.
4. Run your usual load for a few minutes, then read the engine stats (`hit_rate`,
   `host_ms_per_step`). Record a trace (`ec_trace start` ... `ec_trace /path.pkl`) and run
   `tools/cache_sim.py` on it to see what other bank sizes would give.

## Expected performance (estimates, after #9)

From our measurements at 80 slots on a **Gen4 x16** link (121 t/s single stream, ~100 t/s mixed
sessions), scaled for ~85% compute and the n-gram table on disk (−10-16%):

| | Gen4 x16 (your slot) | for reference: Gen5 x16 |
|---|---|---|
| single stream | **~85-100 t/s** | ~100-120 t/s |
| single stream, n-gram table in RAM | ~95-115 t/s | ~110-135 t/s |
| prefill (staging off / on) | ~1.2-1.5k / ~3k t/s | ~2-2.5k / ~4-5k t/s |

These are guesses until someone measures; please open an issue with real numbers.

## Start here today (no extension)

Works now: vLLM's built-in offloader keeps every expert in host RAM and reads them over PCIe;
no cache. Tuned for single-stream speed and low system RAM:

```bash
docker run --gpus all --ipc=host --ulimit memlock=-1 \
  -v /path/to/models:/models:ro -p 8000:8000 \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/Qwen4-35B-A3B-NVFP4 --served-model-name qwen4 \
  --max-model-len 65536 --kv-cache-dtype nvfp4 --kv-cache-memory=920000000 \
  --engram-config '{"disk_offload": true}' \
  --cpu-offload-gb 20 --cpu-offload-params experts \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' \
  --max-num-seqs 2 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
```

| | measured on our card (Gen4 x16, n-gram table in RAM) | expect on a 5070 Ti, Gen4, n-gram on disk |
|---|---|---|
| single stream | 38 t/s | ~30-35 t/s |
| 4 streams total | ~68 t/s | ~55-65 t/s |
| prefill | ~1.2k t/s | ~1-1.2k t/s |
| GPU memory | ~11 GB at 262k context | ~9-10 GB at 64k |
| host RAM | 54 GB (n-gram table in RAM) | ~22-24 GB |

With ~6 GB of GPU memory unused here, raise `--max-model-len` / `--kv-cache-memory` for more
context, or `--max-num-batched-tokens 2048` for faster prefill. The first boot takes a few
minutes (weight load + torch.compile + CUDA graph capture); later boots reuse the compile cache
if you mount a volume at `/root/.cache`.

## Measured reference: experts in host RAM, no cache

vLLM's built-in offloader alone (all experts in host RAM, no cache): drop the `PAPE_*` variables
and `--worker-extension-cls`, keep `--cpu-offload-gb 20 --cpu-offload-params experts`. We
measured 38 t/s single stream, ~70 t/s total at 4+ streams and ~1.2k t/s prefill on a Gen4
link (docs/EXPERIMENTS.md §1); a Gen5 link should roughly double that.
