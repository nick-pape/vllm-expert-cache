# Onboarding: RTX 5070 Ti (16 GB)

How to run Qwen4-35B-A3B NVFP4 on an RTX 5070 Ti with this extension, and what to expect.
The numbers below were **measured in a 16 GB emulation**: the same GB203 chip (RTX Pro 4500,
32 GB) with a GPU "ballast" process holding all but ~16 GB, on a PCIe Gen4 x16 slot, using exactly
the config below. A real 5070 Ti has ~15% fewer SMs, so expect up to ~15% lower speed.

## Status

| | status |
|---|---|
| [#9](https://github.com/nick-pape/vllm-expert-cache/issues/9): boot straight into cache mode on a 16 GB card | **fixed**: the experts are created in host RAM while the model loads |
| [#5](https://github.com/nick-pape/vllm-expert-cache/issues/5): host RAM holds every expert | **fixed (opt-in)**: `-e PAPE_EXPERT_CACHE_HOST_ROWS=190` saves ~4.4 GB once warm, see [Lower system RAM](#lower-system-ram) |
| run on a real 5070 Ti | **reported: 85 t/s single stream, ~1,200 t/s prefill** (with automatic tactic pinning); more numbers welcome against [What to expect](#what-to-expect) |
| faster prefill | **config change, not yet validated on 16 GB**: see the [addendum](#addendum-faster-prefill-config-only) |
| [#1](https://github.com/nick-pape/vllm-expert-cache/issues/1): slower kernel tactic for cache misses | **fixed**: on this setup the extension picks the fastest MoE tactics for host-resident experts at boot (automatic, ~4 s) |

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
| RAM | **32 GB workable, 48 GB comfortable**. Measured on the host: this config uses **~22.4 GB of host RAM** (17.9 GB of it pinned experts, ~4.5 GB the vLLM process); with the host pool (`PAPE_EXPERT_CACHE_HOST_ROWS=190`) ~18 GB once warm. Qwen4's n-gram (Engram/PLE) table (~32 GB) is read from **disk** here (it would otherwise sit in RAM). Pinned memory can't be swapped. |
| disk | the model (~42.5 GB) on an NVMe SSD; the n-gram table is read from it at run time |
| Docker | `--ipc=host` (shared memory) and `memlock` unlimited (pinned memory) |
| CPU | not on the hot path (no CPU expert compute), any recent desktop CPU |
| display | if the card also drives a monitor, subtract 0.3-1 GB from the GPU budget below |

## GPU memory budget

Measured with the config below (16 GB emulation):

| | |
|---|---|
| weights on the GPU after load (attention, shared experts, embeddings, MTP draft incl. its BF16 experts) | **6.93 GiB** |
| KV cache, NVFP4, 64k context (`--kv-cache-memory=920000000`) | 0.86 GiB (70,135 tokens) |
| expert bank, 72 slots/layer (backed on the first request) | 4.84 GiB |
| **vLLM total, steady** | **~14.8 GB** |
| **vLLM peak (boot + first requests)** | **~15.2 GB** (a 5070 Ti has ~15.9 GB usable without a display) |

Each 32 bank slots = 2.1 GiB; KV costs ~6.8 MiB per 1k tokens (+~0.4 GiB fixed). If the card
also drives a monitor, lower `PAPE_EXPERT_CACHE_ACTIVE` to 64 (−0.5 GiB) or 56 (−1 GiB).

## Suggested config

Exactly what was tested (adjust the two paths):

```bash
docker run --gpus all --ipc=host --ulimit memlock=-1 -p 8000:8000 \
  -e VLLM_SERVER_DEV_MODE=1 -e PYTHONPATH=/ext \
  -e PAPE_EXPERT_CACHE_SLOTS=96 \
  -e PAPE_EXPERT_CACHE_ACTIVE=72 \
  -e PAPE_EXPERT_CACHE_POLICY=classlru -e PAPE_EXPERT_CACHE_BUDGET=2 \
  -v /path/to/vllm-expert-cache:/ext:ro -v /path/to/models:/models:ro \
  -v vllm-cache:/root/.cache \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/Qwen4-35B-A3B-NVFP4 --served-model-name qwen4 --trust-remote-code \
  --max-model-len 65536 --kv-cache-dtype nvfp4 --kv-cache-memory=920000000 \
  --gpu-memory-utilization 0.9 \
  --engram-config '{"disk_offload": true}' \
  --cpu-offload-gb 20 --cpu-offload-params experts \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}' \
  --max-num-seqs 2 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enable-sleep-mode --worker-extension-cls pape_vllm_ext.extension.PapeExtension
```

`/path/to/vllm-expert-cache` is a checkout of this repo (it puts `pape_vllm_ext` and its plugin
entry point on `PYTHONPATH`). The `vllm-cache` volume keeps torch.compile / FlashInfer caches, so
boots after the first are faster.

Why each choice:

- **`--cpu-offload-params experts`**: with the extension, the experts are created directly in its
  host-RAM layout while the model loads (vLLM never holds a second copy), and vLLM starts in cache
  mode. There is no `full` profile on this card (it's refused).
- **Bank 72 slots** (`SLOTS=96` reserved so it can grow live with `set_bank_slots`): the biggest bank
  that leaves ~0.7 GiB at peak. Bank size is the main single-stream lever (our static test:
  32 -> 64 -> 96 slots took one stream from 56 -> 71 -> 114 t/s).
- **MTP on**: MTP is the other big single-stream lever. It costs ~1.8 GiB (~27 slots) and makes
  each step touch ~1.7x the experts, but drafts a token per step. Measure both ways (tradeoffs).
- **64k context, 2 sequences, 512-token chunks, graphs up to 4 tokens** (= 2 sequences x (1 + 1
  MTP token)): the smallest KV, activations and graph memory that still leave room for a second
  request; every GiB saved here is ~15 more bank slots. Capture sizes must cover
  `max-num-seqs x (1 + MTP tokens)`, or steps fall back to eager at ~1/4 speed.
- **n-gram table on disk** (`--engram-config '{"disk_offload": true}'`): saves ~32 GB of RAM; we
  measured −10% to −16% decode for it. The OS page cache keeps the hot rows in free RAM anyway.
- **Staging off**: on this card it costs bank slots for little gain; bigger chunks are the better
  prefill lever (see the [addendum](#addendum-faster-prefill-config-only)).
- **`--kv-cache-memory`** explicit (bytes): the bank is allocated after vLLM's own sizing, so
  vLLM must not size the KV cache to fill the card.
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
2. **The experts are held once** (automatic): the extension creates them directly in its host-RAM
   layout during load, so vLLM never keeps a second pinned copy.
3. **Fewer sequences**: `--max-num-seqs 1` trims the vLLM process a little (small, ~hundreds of MB).
4. **Host pool** (`-e PAPE_EXPERT_CACHE_HOST_ROWS=190`, recommended): host RAM holds only the
   experts that aren't in the bank, instead of all 256 per layer. With the 72-slot bank: **−4.4 GB**
   steady state (~22.4 -> ~18 GB) for ~0.4 points of hit rate and ~1.5% throughput (measured on
   identical traffic; about the run-to-run noise); `220` saves ~2.3 GB. Minimum =
   `256 - bank slots + 6` (with another `PAPE_EXPERT_CACHE_ACTIVE`, use that).
   It switches on by itself a few minutes after boot, once the bank has filled; **the boot peak
   is unchanged** (all experts land in host RAM while the model loads), so size RAM for ~22 GB at
   startup. Off (`256`, the default) is exactly the old behaviour.
5. Don't size RAM below ~24 GB: pinned memory can't be swapped, and the OS needs room.

### Increase single-stream speed (tokens/s for one request)

1. **Bigger expert bank** (the main lever): free GPU memory elsewhere and raise
   `PAPE_EXPERT_CACHE_ACTIVE` (and `PAPE_EXPERT_CACHE_SLOTS` if you go past 96):
   - shorter context: 64k -> 32k frees ~0.2 GiB (~3 slots);
   - `--max-num-seqs 1` with `cudagraph_capture_sizes [1,2]`: ~0.2-0.3 GiB (~4 slots);
   - no display on the card: 0.3-1 GB (~5-15 slots).
2. **MTP on vs off**: on (default) drafts a token per step; off frees ~1.8 GiB = ~27 more slots
   (72 -> ~99) and each step touches fewer experts. Measure both on your load; on our card MTP
   was the bigger win, but our bank was larger.
3. **n-gram table in RAM** (drop `--engram-config`): +10-16%, costs ~32 GB RAM.
4. **Faster PCIe**: a CPU-attached Gen5 x16 slot roughly doubles the speed of every cache miss.
5. **Keep the hit rate up**: `PAPE_EXPERT_CACHE_BUDGET=2` (1 costs ~1 point); ClassLRU policy.
6. **Vision off** if you don't send images: see the [addendum](#addendum-faster-prefill-config-only);
   ~850 MiB of vision weights is ~12 more slots.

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

1. **Bigger chunks**: `--max-num-batched-tokens 2048` (or 1024): ~1.3-1.8k -> ~3k t/s in the 16 GB
   emulation, decode unchanged; costs ~0.7 GB. See the [addendum](#addendum-faster-prefill-config-only)
   for how to pay for it.
2. **Staging** (`PAPE_EXPERT_CACHE_STAGE=1`): with 2048-token chunks it only sped up the *first* long
   prompt after boot (steady prefill ~3k t/s either way) and cost 0.3-0.6 GiB: not worth it on 16 GB.
   It helps more on cards with memory to spare (3x on our 32 GB card, big chunks).
3. **Bigger bank**: cached experts skip PCIe during prefill too.
4. **Faster PCIe**: Gen5 x16 roughly doubles staging copies and misses.
5. **Prefix caching** (on by default): repeated system prompts and conversation history are
   not re-read at all, which matters more than raw prefill speed for chat and agents.

## Tradeoffs

The sliders, roughly in order of impact. "Slots" = bank slots per layer (32 slots = 2.1 GiB).

| slider | this config | turn it to | you gain | you pay |
|---|---|---|---|---|
| **MTP** (`--speculative-config`) | on | off | ~1.8 GiB -> ~27 more slots (72 -> ~99), fewer experts per step (no draft verification) | the drafted token per step; MTP gave the bigger single-stream win on our card, but with a smaller bank it's worth measuring |
| **n-gram table** (`--engram-config`) | on disk | in RAM (drop the flag) | +10-16% decode | ~32 GB more system RAM |
| **host pool** (`PAPE_EXPERT_CACHE_HOST_ROWS`) | 256 (off) | 220 / 190 | −2.3 / −4.4 GB system RAM once warm | −0.1 / −0.4 points of hit rate, ~1.5% t/s (measured); boot peak unchanged |
| **context** (`--max-model-len`, `--kv-cache-memory`) | 64k | 128k / 262k | longer conversations | 0.45 / 1.25 GiB -> ~7 / ~19 fewer slots (1 GiB of KV ~ 150k tokens) |
| **concurrency** (`--max-num-seqs`, capture sizes) | 2 | 4 (sizes `[1,2,3,4,6,8]`) | more requests at once (decode scales with batching) | ~0.3-0.5 GiB more activations/graphs; misses grow with the union of experts per step |
| **chunk size** (`--max-num-batched-tokens`) | 512 | 2048 | prefill ~1.3-1.8k -> ~3k t/s (emulation) | ~0.7 GB GPU memory (~10 slots, or pay with vision off) |
| **vision** (`--language-model-only`) | on | off | ~850 MiB: ~12 slots or ~64k more context (estimate) | no image input |
| **prefill staging** (`PAPE_EXPERT_CACHE_STAGE`) | off | on | faster *first* long prompt after boot; little at 2048-token chunks | 0.3-0.84 GiB -> 5-13 fewer slots |
| **promotion budget** (`PAPE_EXPERT_CACHE_BUDGET`) | 2 | 1 | fewer PCIe copies | ~1 point of hit rate |
| **PCIe slot** | — | a CPU-attached Gen5 x16 slot | ~2x faster misses | — |

How to measure a change: run your normal load for a few minutes and read `expert_offload_status`
(hit rate, engine ms/step), or record a trace (`ec_trace`) and replay it through
`tools/cache_sim.py --slots 64,80,96,107` to see what each bank size would give.

## What to expect

Measured in the 16 GB emulation with the config above (with automatic tactic pinning). On a real
5070 Ti allow up to ~15% lower speed (fewer SMs); runs on the same machine varied by up to ~8%. If
you are far below these, something is wrong: see the checks after the table.

| check | expected | how to see it |
|---|---|---|
| boot log | `born_on_host: 160`, `pape tactics: auto-pinned for host-resident experts: {...}`, `Model loading took 6.93 GiB`, `GPU KV cache size: 70,135 tokens`; on the first request `expert cache: bank backed (first step) ... 'slots': 72` | `docker logs` |
| boot time | ~2-2.5 min (first boot: several more minutes of torch.compile / autotuning) | |
| GPU memory | steady ~14.8 GB, peak ~15.2 GB | `nvidia-smi` |
| host RAM | ~27 GB used by vLLM | `free -g` before / after |
| profile | `"profile": "cache"`, `"bank_slots": 72` | `POST /collective_rpc {"method":"expert_offload_status"}` |
| answers | correct (e.g. "17 * 23" -> 391); exact wording varies run to run (MTP + batching) | |
| **single stream** | **~104 t/s** (5070 Ti: ~90-104; before tactic pinning ~88-96) | a 400-token reply |
| 2 streams | ~145 t/s total | |
| 4 requests at once | ~175 t/s total (2 run, 2 queue: `--max-num-seqs 2`) | |
| mixed chat sessions | ~100 t/s | |
| prefill | ~1,100 t/s (an 18k-token prompt takes ~16 s); see [Increase prefill speed](#increase-prefill-speed-long-prompts) | |
| hit rate | ~55% in the first minute, ~84% after a few minutes of use | `engine.hit_rate` in the status |
| engine overhead | 2.4-3 ms per step | `engine.host_ms_per_step` |
| `set_expert_profile("offloaded")` (no cache) | ~41 t/s single stream | for comparison |
| `set_expert_profile("full")` | refused: "needs 17280 MiB, ... available" | |

**If single-stream speed is well below ~80 t/s:**

1. Status says `"profile": "cache"` and `bank_slots` 72? If `bank_slots` is 0, either no request has
   run yet (the bank is backed on the first one), or the bank **didn't fit** after a config change
   (bigger chunks, longer context) and the cache is running empty: lower `PAPE_EXPERT_CACHE_ACTIVE`
   until it shows up, or call `set_bank_slots` / `fit_bank` live.
2. `engine.hit_rate` above ~75% after a few minutes of normal use? A low rate means the bank is too
   small for the load, or the traffic is unusually varied.
3. PCIe link: `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`
   **while generating** should show gen 4 (or 5) and width 16. Width 8 or 4 (a chipset slot, or a
   second GPU sharing lanes) halves or quarters every cache miss.
4. A display on the card, or other GPU processes: `nvidia-smi` should show only vLLM.
5. CUDA graphs: the log must not warn about falling back to eager mode; the capture sizes must
   cover `max-num-seqs x 2` (with MTP).
6. The n-gram table on a slow disk: put the model on NVMe (or keep the table in RAM if you can
   spare ~32 GB).

**If the automatic tactic pinning seems to make things slower** (compare the `auto-pinned` boot line's
`ms` with `default_ms`): add `-e PAPE_EXPERT_CACHE_AUTO_TACTICS=0` and restart; that is exactly the
behaviour before it existed. Nothing is persisted, so it's fully reversible.

**If it fails to start:** out of memory at boot -> lower `PAPE_EXPERT_CACHE_ACTIVE` (64, 56) and
make sure nothing else uses the GPU; `memlock` errors -> `--ulimit memlock=-1`.

## Addendum: faster prefill (config only)

Measured on 2026-12-06 in the 16 GB emulation. **Not yet validated against a true 16 GB budget**:
that day the emulation had ~0.9 GB more headroom than a real card, so check `bank_slots` (below).

**Raise the prefill chunk size.** Each engine step reads every layer's uncached experts over PCIe
once, however many tokens it processes, so fewer, bigger steps share those reads:

| `--max-num-batched-tokens` | prefill (1st / 2nd long prompt) | single stream | extra GPU memory |
|---|---|---|---|
| 512 (suggested config) | ~1,300 / ~1,800 t/s (his card: ~1,200) | ~100 t/s | — |
| **2048** | **~1,900 / ~3,100 t/s** | ~95-106 t/s | **~0.7 GB** |

A real 5070 Ti doesn't have a spare 0.7 GB with 72 slots, so pay for it one of two ways:

| if you... | change | expected |
|---|---|---|
| **don't send images** (recommended) | `--max-num-batched-tokens 2048` + `--language-model-only` | vision's ~850 MiB pays for the bigger chunks: likely all 72 slots kept, ~3k t/s prefill |
| need images | `--max-num-batched-tokens 1024` + `PAPE_EXPERT_CACHE_ACTIVE=64` | about half the memory cost; a few slots fewer; prefill between the two rows above |

Both rows are estimates until measured on a true 16 GB budget, and that `--language-model-only`
skips Qwen4's vision weights is not yet confirmed. To check on your card after the change:

1. send a few requests, then `expert_offload_status`: **`bank_slots` must be 72** (or 64). If it is 0,
   the bank didn't fit: lower `PAPE_EXPERT_CACHE_ACTIVE` by 8 and retry;
2. `nvidia-smi` under load: some headroom left (~0.3 GB+);
3. time a long prompt (~10k+ tokens): ~2.5-3k t/s on the second one.

Prefill staging (`PAPE_EXPERT_CACHE_STAGE=1`) is **not** recommended here: with 2048-token chunks it
only sped up the first long prompt after boot and cost 0.3-0.6 GiB (issue #17).

## Without the extension

vLLM's built-in offloader alone keeps every expert in host RAM and reads them over PCIe; no cache.
Useful as a baseline, or if the extension misbehaves. Tuned for single-stream speed and low system RAM:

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

| | measured on our card (Gen4 x16, n-gram table in RAM) | measured in the 16 GB emulation (n-gram on disk) |
|---|---|---|
| single stream | 38 t/s | 29 t/s (5070 Ti: ~25-29) |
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
