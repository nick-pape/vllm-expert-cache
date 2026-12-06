# Experiments log

Everything measured while building this, in order, including what didn't work. One machine
throughout: RTX Pro 4500 Blackwell (32 GB, PCIe **Gen4 x16**), dual-channel DDR4 host, Proxmox
LXC. Model: Qwen4-35B-A3B NVFP4 (ModelOpt: NVFP4 experts; 40 MoE layers x 256 experts, top-8,
1.6875 MiB per expert, 16.7 GiB of experts in all), MTP speculative decoding (1 token), KV pool
262k tokens, `--max-num-seqs 8 --max-num-batched-tokens 2048`, CUDA graphs for 1-16 tokens.
vLLM `0.1.dev26393`. Two small models (ASR, TTS, ~3 GB) share the GPU.

"t/s" = generated tokens/s summed over streams, 400-token replies; "session throughput" =
tokens/s over a mix of multi-turn sessions (chat, code, tool-calling agent turns with a long
system prompt, short voice turns, long-document summaries; 1/2/3/4 concurrent sessions 75/15/5/5%
of the time; 40% with thinking on). Greedy answers on 20 fixed prompts are compared against
the normal model's own run-to-run variation (MTP + batching make even two normal runs differ:
4/20 identical), so "correct" = within that noise floor and factually right.

## 0. Why

| | |
|---|---|
| normal vLLM | 177 t/s alone, 532 at 4 streams, 890 at 8; prefill 10.9-11.2k t/s |
| lending ~14 GiB, before | stop vLLM, serve a llama.cpp fallback (~45 t/s, one request at a time); back = cold start, ~310 s of errors |
| sleep mode instead | rejected: a sleeping vLLM kept ~60 GB of host RAM (24 GB pinned weight backup + 32 GB n-gram table) and ran the host out of memory; level-2 sleep crashed on reload for this model |

## 1. Phase 0: can experts live in host RAM at the same addresses?

**VMM micro-benchmark** (`cuMemCreate(HOST_NUMA)` mapped at an existing device virtual address):
reads at **26.8 GB/s** (= plain zero-copy `cudaHostAlloc`, = the Gen4 link), remap in
milliseconds, a captured CUDA graph replays correctly after the remap.

**TMA from host pages** (the CUTLASS MoE kernel loads weights with `cp.async.bulk.tensor`):

| case | TMA read | data |
|---|---|---|
| device memory at the VA | (L2-resident) | ok |
| host memory at the same VA, tensor map encoded after the remap | 26.7 GB/s | ok |
| host memory, tensor map encoded **before** the remap (what cached descriptors / graphs see) | 26.7 GB/s | ok |
| `cudaHostAlloc` zero-copy | 26.7 GB/s | ok |

**Segment map** (vLLM's sleep-mode allocator, one VMM allocation per segment): 160 expert
tensors (40 layers x w13, w2, w13 scale, w2 scale); 147 own their whole segment; 13
`w2_weight_scale` (16 MiB) share a 20 MiB segment with that layer's shared expert.

**vLLM's own UVA offloader** (`--cpu-offload-params experts`), as a first speed estimate:

| | normal | all experts in host RAM |
|---|---|---|
| t/s at 1 / 2 / 4 / 8 streams | 174 / 312 / 524 / 892 | 38 / 50 / 68 / 70 |
| prefill (18k prompt) | 10.9k t/s | 1.2k t/s |
| GPU used (incl. ASR+TTS) | 30.5 GB | 14.0 GB |
| host RAM used by vLLM | 37 GB | 54 GB |

Decode scales with batching (unlike the llama.cpp fallback, whose total throughput *dropped*
with more slots because it computes missed experts on the CPU) but flattens at ~70 t/s as PCIe
saturates.

## 2. The toggle (`expert_offload.py`)

Swap each exclusive expert segment's physical backing between device and host memory, engine
paused (`/pause?mode=keep`: requests keep their place and KV).

| | |
|---|---|
| offload / restore | 3.6-4.6 s / 1.5-1.8 s, steady over 17 cycles |
| CUDA graph recapture | none |
| GPU memory after each restore | identical every cycle |
| 4 streams generating across a switch | 4/4 completed |
| speed, all on host | 37-38 t/s alone, 67-72 at 4 streams |
| production lease | low mode in 8.4 s; 10.6 GB used on the card; back in ~2 s (was ~310 s) |

Deployment lessons: a relative bind mount under Portainer resolves inside Portainer's own
container and arrives **empty** (vLLM could not import the extension: a 19-minute outage); the
fix was a `FROM scratch` data image mounted as an image volume, **pinned to an immutable tag**
(Compose pulls a missing image-volume source, but never refreshes `:main`).

## 3. Research before the cache

- **llama.cpp, our fork vs upstream `--moe-cache-mib`:** about level on decode at equal VRAM
  (99 vs 92 t/s), but upstream's design is better: one slot holds a whole expert (gate+up+down+
  scales), one pool shared by all layers, the lookup is a graph node (`get_rows(slot_map, ids)`)
  never a patch at compute time, prefill bypasses the cache, ClassLRU eviction (+6-7% over SLRU;
  87.6% hits vs 93.8% Belady). Its miss path (host sync per layer, upload or CPU compute) can't
  run inside a captured CUDA graph.
- **vLLM upstream:** no merged expert cache. #37190 (Triton only, piecewise graphs; its id
  remap broke FP8 because scales stayed indexed by expert), #56177 (closest: NVFP4, full
  graphs, device-side LRU, shared bank; Marlin only), #57794 (two-pass MoE: rejected, not
  bit-exact). Thread data: usage-aware placement +73% (1 stream) / +130% (8) vs by-layer;
  counting experts as a separate op costs 3.7-9.6%: fuse it; prefetch doesn't pay at batch 1.
- **vLLM's EPLB** already remaps expert ids inside the captured graph and counts use in the same
  Triton kernel, with tables updated in place between steps. It can't be enabled on one GPU,
  but its per-layer state object can be attached to any router.

## 4. Cache spikes (what broke)

| attempt | result | fix |
|---|---|---|
| one bank shared by all layers (3,640 slots: every layer's kernel sees 3,896 experts) | OOM at warm-up: FlashInfer's workspace grows with the expert count, ~887 MB per buffer | a bank per layer (96 slots -> 352 rows: no measurable cost) |
| copy each expert tensor into the new layout | OOM: the sleep-mode allocator keeps freed weight blocks in its pool, so a copy doubles VRAM | **alias**: map the allocator's own physical handle at the new address too (keep the old tensor alive so the allocator never frees it) |
| bank rows left unmapped while unused | illegal address during FlashInfer's autotune (it routes tokens to random rows) | back every unused bank page with one shared 2 MiB dummy page |
| rebuild the MoE kernel around the new tensors | garbage output | the rebuild re-runs `process_weights_after_loading`, multiplying `w13/w2_weight_scale_2` by the input scales a second time; copy the fused values back afterwards |
| turn the bank on with experts still on the GPU | OOM (6.3 GiB doesn't fit) | experts to host first, then the bank (that's the real low-mode order anyway) |

Normal mode with the layout: **177 / 532 t/s, 11.2k prefill** (unchanged).

**Static placement** (top-N experts per layer by use counts from 10 unrelated prompts, never
swapped), experts in host RAM:

| bank | slots/layer | 1 | 2 | 4 | 8 streams (t/s) |
|---|---|---|---|---|---|
| none | 0 | 32 | | 56 | |
| 2.1 GiB | 32 | 56 | 91 | 100 | 116 |
| 4.2 GiB | 64 | 71 | 144 | 131 | 188 |
| 6.3 GiB | 96 | 114 | 157 | 217 | 355 |

```mermaid
xychart-beta
    title "Static expert cache: single-stream t/s vs bank size (GiB)"
    x-axis [0, 2.1, 4.2, 6.3]
    y-axis "t/s" 0 --> 130
    line [32, 56, 71, 114]
```

Per-layer coverage of uses by the top-k experts (10 varied prompts): top-8 15%, top-32 41%,
top-64 63%, top-96 78%, top-128 88%, top-192 98%: routing is broad, so a static set can't do
well; the cache has to follow the conversation.

## 5. Routing trace + simulator

10 minutes of the session workload in normal mode, counters copied asynchronously every step:
**57,029 engine steps** (81% single-stream decode = 2 tokens per step with MTP, 14% two
streams, 308 prefill chunks); ~15 unique experts per layer per decode step.
`tools/cache_sim.py` replays it with our mechanics (misses read from host during the step,
promotions between steps, prefill steps don't update the policy), 10 of 40 layers sampled.

Decode hit rate, 2 promotions per layer per step:

| policy | 32 slots (2.1 GiB) | 64 (4.2 GiB) | 96 (6.3 GiB) | copies/step @96 |
|---|---|---|---|---|
| static, top-N over the whole trace (hindsight) | 36.1 | 59.4 | 75.3 | 0 |
| SLRU (50/50) | 37.2 | 63.0 | 79.0 | 12.9 |
| LFU with decay (half-life 256) | 54.4 | 76.1 | 87.3 | 1.3 |
| LRU | 57.5 | 79.1 | 89.4 | 8.3 |
| ClassLRU + admission control | 59.3 | 79.9 | 89.8 | 2.7 |
| **ClassLRU (half-life 64)** | **65.3** | **83.1** | **91.2** | 7.7 |
| Belady (perfect foresight, upper bound) | 79.1 | 91.1 | 95.8 | |

```mermaid
xychart-beta
    title "ClassLRU (line 1) vs Belady bound (line 2) vs best static (line 3): hit %"
    x-axis "bank slots per layer" [32, 64, 96]
    y-axis "hit %" 30 --> 100
    line [65.3, 83.1, 91.2]
    line [79.1, 91.1, 95.8]
    line [36.1, 59.4, 75.3]
```

Promotion budget 1 -> 2 -> 8 per layer per step adds at most 1.6 points; ClassLRU half-life
64 vs 256: within 1 point.

## 6. The live engine

96 slots (6.3 GiB), experts in host RAM, 4 minutes of sessions per row:

| | session t/s | 1 / 2 / 4 / 8 streams | live hit rate | engine ms/step |
|---|---|---|---|---|
| static warm start (no swapping) | 67 | 74 / 108 / 145 / 168 | | |
| **ClassLRU** | **122** | 117 / 202 / 299 / 369 | 87.1% | 5.1 |
| ClassLRU + admission | 104 | 114 / 216 / 282 / 334 | 85.0% | 6.8 |
| LRU | 114 | 121 / 204 / 249 / 297 | 86.5% | 3.8 |
| normal (all on GPU) | 170 | 177 / ~310 / 532 / ~890 | | |

The per-layer Python policy cost ~5 ms per step; a vectorised ClassLRU for all 40 layers as CPU
tensor ops (`VecClassLRU`) makes **identical decisions** (91.52% vs 91.52% on the trace) in
**0.6 ms**.

Profile switches through the extension: cache -> offloaded 0.53 s, offloaded -> cache 0.83 s;
cache -> full refused cleanly when the restore wouldn't fit (ASR/TTS still on the GPU in that
test), serving continued.

**Live resize** (4 streams generating during every resize; static placement after each):

| bank slots/layer | resize | free GPU | 1 / 4 streams | streams completed |
|---|---|---|---|---|
| 96 -> 32 | 0.34 s | 15,153 MiB | 45 / 81 | 4/4 |
| 32 -> 64 | 0.21 s | 12,993 MiB | 86 / 167 | 4/4 |
| 64 -> 96 | 0.22 s | 10,833 MiB | 125 / 202 | 4/4 |
| 96 -> 0 | 0.59 s | 17,313 MiB | 32 / 51 | 4/4 |
| 0 -> 96 | 0.52 s | 10,833 MiB | 123 / 235 | 4/4 |

Exactly 2.1 GiB per 32 slots, and back to the same numbers: no leak, no errors, no recapture.

## 7. Shipped configuration (80 slots, 5.3 GiB)

80 keeps the lend-out promise (>= 14 GiB free with ASR/TTS moved to the CPU).

| | first version | after follow-ups |
|---|---|---|
| session throughput | 91 t/s | 100.6 t/s |
| 1 / 4 streams | 112 / 265 | 121 / 280 |
| prefill | ~1.5k t/s | ~3.7k t/s (staged) |
| live hit rate | 79% | 82% |
| engine host time | 3.6 ms/step | 2.9 ms/step |
| production lease: switch / GPU freed / first chat / back | 8.0 s / 16.0 GB / 55 t/s (cold cache) / ~2 s | 6.6 s / 15.6 GB / 94 t/s / ~2 s |

## 8. Follow-ups

**Engine overhead.** Per-phase timers: promotion copy setup 1.15 ms, policy 0.69, evictions
0.43, publishing 0.33, counter fold 0.25 (ms/step). All of a step's promotion copies now go in
one `cuMemcpyBatchAsync`; slot lookup is O(1).

**A promotion leak that didn't matter.** Evicted slots were held back until the map upload
completed, so once the bank was full, half the promotions found no free slot and were dropped.
Reusing freed slots in the same tick (safe: the copy stream waits on that upload) made 2.6x more
promotions land, and the hit rate **did not move** (79.2% -> 79.2%).

**Lag study** (ClassLRU, 80 slots; promotions visible N steps late; "defer" keeps victims
visible until their replacement is):

| lag (steps) | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| hit % | 87.5 | 86.2 | 85.4 | 84.6 |
| hit %, deferred eviction | 87.5 | 86.5 | 86.0 | 85.6 |

```mermaid
xychart-beta
    title "Hit rate vs promotion lag (80 slots, ClassLRU)"
    x-axis "lag (engine steps)" [0, 1, 2, 3]
    y-axis "hit %" 80 --> 90
    line [87.5, 86.2, 85.4, 84.6]
```

**Replaying the live run.** A routing trace recorded *in cache mode* (bank hits folded back to
experts), replayed through the simulator: ClassLRU **86.5%** vs **81.7%** live; Belady 93.2%.
So ~5 points are engine mechanics: vLLM schedules a step ahead of the GPU, counters land a step
late, copies publish a step after they finish (3-4 steps of lag in all). Open.

**Prefill staging.** Big steps run eagerly; a per-layer hook copies the next layer's non-cached
experts into one of two 432 MiB staging buffers on a stage stream (event-ordered), and the router
uses a prefill map for that call:

| prefill t/s (18k-token unique prompt) | unstaged | staged |
|---|---|---|
| all experts in host RAM | 674-689 | **2,115-2,140** |
| host RAM + 80-slot cache | 1,205 | **3,701** (min 2,048 tok) / **3,788** (min 512 tok) |
| normal | 10,782-11,020 | (unused) |

Holding promotions while a big step is in flight alone gave +16% (1.5k -> 1.74k).

**Copied scales.** The 13 `w2_weight_scale` tensors sit at the *end* of their 20 MiB segment
(offset 4 MiB, after the shared expert), so the whole segment is mapped just before our rows:
all 160 tensors aliased, +156 MiB free in normal mode. They stay on the GPU in every profile
(the shared expert runs on every token).

**Slower with nothing cached** (all experts in host RAM, 1 / 4 streams):

| kernel rows per layer | t/s |
|---|---|
| 256 (no layout, whole-segment offload) | 37 / 67 |
| 288 (32-slot bank) | 35-40 / 67-68 |
| 352 (96-slot bank) | 30-32 / 51-56 |
| 608 (96 + staging) | 31 / 57 |

The layout itself is free; above ~288 rows FlashInfer's autotuner (tuned at boot with weights on
the GPU, cached by shape) picks a tactic that is worse for host-resident weights. Open; likely
also slows cache-mode misses.

## 9. Live resize under the engine (#4)

Production flags, cache mode, 4 streams generating during every resize (`set_bank_slots`):

| resize | time | free memory change | evicted / compacted | streams | invariants |
|---|---|---|---|---|---|
| 80 -> 32 | 0.42 s | +3,280 MiB | 1,920 / 765 | 4/4 | clean |
| 32 -> 64 | 0.19 s | −2,160 MiB | — | 4/4 | clean |
| 64 -> 96 | 0.19 s | −2,160 MiB | — | 4/4 | clean |
| 96 -> 0 | 0.64 s | +6,480 MiB | 3,840 / 0 | 4/4 | clean |
| 0 -> 72 | 0.51 s | −4,960 MiB | — | 4/4 | clean |

- **Learned state survives:** hit rate in the minute after a 96 -> 64 shrink: 82.0% live vs
  80.7% after a clean restart at 64.
- **`fit_bank`** ("leave X free"): 12 GiB -> 68 slots, 12,649 MiB free; 14 GiB -> 38 slots,
  14,649 MiB; 16 GiB -> 8 slots, 16,729 MiB.
- **Stress:** 20 random resizes (0-96) in 2 minutes under continuous mixed load: no request
  errors, invariants clean, answers correct. Free memory ended 520 MiB below the start (bank
  accounting exact; probably PyTorch's allocator cache from the load, not verified).
- **Reserving 160 slots** instead of 96 (production flags, staging on): out of memory on the
  first request in normal mode (FlashInfer workspace grows with the kernel's row count).

## 10. MoE kernel tactics for host-resident experts (#1)

FlashInfer's autotuner picks among ~16 CUTLASS tactics per GEMM, timed with the weights on the GPU,
where they are within a few percent of each other. Timing one layer per forced tactic
(`ec_tactic_bench`), 608 kernel rows:

| one layer's expert GEMMs | tuned | best | change |
|---|---|---|---|
| host-resident (misses), M=2 | 1.40 ms | 1.11 ms (gemm1 12) | −21% |
| host-resident, M=8 | 5.05 ms | 3.87 ms | −23% |
| host-resident, M=64-512 (prefill chunks) | 21.8-24.7 ms | 16.7-19.6 ms | −21 to −23% |
| bank (hits), any M | 0.27-0.32 ms | within ±3% | — |

A pinned host-friendly table in normal mode (experts on the GPU) cost 15-18% at 4 streams, and the
tactic is baked into the CUDA graphs at capture, so pinning is only automatic when the experts start
in host RAM (small GPUs). The first automatic version compared against the "tuned" tactic before
vLLM's warm-up had loaded the persisted winners (so it saw FlashInfer's default) and pinned nothing;
it now pins the measured best unconditionally.

16 GB emulation, the onboarding config, same day, minutes apart:

| | unpinned | auto-pinned |
|---|---|---|
| single stream | 88 t/s | **104** (+18%) |
| 2 streams | 141 | 145 |
| 4 requests (2 at a time) | 139 | **176** (+27%) |
| mixed sessions | 79.8 | **100.5** (+26%) |
| prefill (unstaged) | 782 | **1,100** (+41%) |
| no cache (`offloaded`) | 30 | 41 (+37%) |

(The unpinned run was ~8% slower than an identical run earlier the same day: run-to-run variance on a
shared host; the test vLLM's disk reads for the n-gram table were only ~13 MB/s.)

## 11. Host pool: host RAM only for the experts that don't fit (#5)

Full mode already holds no expert in host RAM (`move_rows("gpu")` releases the pinned copy); the
production process's 37 GB RSS is the 32 GiB n-gram table (`disk_offload` is vLLM's own flag)
plus ~4.4 GB of process. In cache mode every expert was pinned (16.7 GiB) even with 72-128 per
layer also in the bank. Host RAM measured on the host (the pinned memory is allocated by the driver
and invisible to the container's accounting): the 16 GB config's vLLM freed **22.4 GB** on exit.

Design: the host rows become a pool of H rows per layer, reached through the same expert->row map
as the bank. Uncached experts live in a host row; a promoted expert drops its host copy when free
rows run short; evicting one without a copy copies it back (D2H, own stream) and publishes the host
row when the copy lands.

Simulated first (`cache_sim.py --host-rows --evict-lag`, both traces): −0.8 points of hit rate at
H=220 and −1.6 at the minimum (H=190, 72 slots) with a one-step copy-back; −2.6 if it took two
steps. Measured `ec_bw`: D2H runs at 27.7 GB/s idle and 26.6-27.5 under load (H2D drops to
15-24 GB/s under load, competing with misses): a step's ~43 copy-backs take ~2.7 ms.

Two bugs found on the GPU:
- a promotion that found its slot still being copied back was dropped while its eviction stood
  (the bank ran short); now it waits and is copied when the slot frees;
- the EPLB counters count physical rows, so with the pool the policy credited expert e's use to
  row j's id and promoted the wrong experts (**47% hits**); the engine now snapshots the host-row
  owners per step and folds the counters back.

Measured after the fixes (16 GB emulation, onboarding config, 72 slots, 12 seeded sessions per
point; identical traffic twice differs by 0.5 points):

| H | expert host RAM | hit | sessions | single stream |
|---|---|---|---|---|
| 256 (off) | 16.7 GiB | 82.8-82.9% | 105.5-107.7 t/s | 106-118 |
| 220 | 14.5 GiB | 82.9-83.1% | 106.8-108.3 | 112-120 |
| 190 (minimum) | 12.6 GiB | 82.3% | 105.6 | 106 |

Same boot, identical soak traffic (2 x 10 seeded sessions per setting, switched live with
`set_host_rows`, pool off measured first and last to see drift):

| H | hit | sessions |
|---|---|---|
| 256 (off; start / end) | 79.6% / 79.2% | 99.8 / 100.0 t/s |
| 220 | 79.3% | 98.6 |
| 190 | 79.0% | 98.4 |

Both pool sizes cost about as much as the run's own drift (−0.1 to −0.4 points, ~1.5% t/s).

Validation at H=190 set at boot (the onboarding use): 10-minute soak, 6 live bank resizes (shrinks
grow the pool: 198, 222, back to 190), an offloaded <-> cache round trip; the hidden fact in a
~7.5k-token prompt and `ec_check` clean after every block; no errors.

Host level: the run that exited with H=190 freed 18.7 GB vs 22.4 GB without the pool. Activation /
re-compaction takes ~4 s (between steps). Not supported yet: the production lease path (rows
aliased to the allocator, and 13 layers whose w2 scales share a segment with the shared expert);
the boot peak (experts are loaded into all 256 rows first).

## 12. Open

- Seed/override FlashInfer's tactic for the big layout (or re-tune in cache mode).
- Close the ~5-point engine-lag gap (publish sooner, earlier counters); ~1.2 ms/step of copy
  bookkeeping left.
- Host RAM holding only the experts not in the bank (eviction becomes a write-back).
- A full bank-size curve (0-192 slots) with the live engine.
- A cross-layer pool once resizing works (hot layers borrow slots).
