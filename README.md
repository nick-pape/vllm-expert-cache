# vllm-expert-cache

A **dynamic MoE expert cache for vLLM**, shipped as a plugin + worker extension (no fork):
keep a model's MoE experts in pinned host RAM, keep the *hot* ones in a GPU bank, and swap
them in and out while vLLM serves, inside captured CUDA graphs.

Built for a homelab where one 32 GB GPU is shared between an always-on LLM
([Qwen4-35B-A3B NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) on vLLM) and occasional jobs that need ~14 GiB of it for a while (training runs). Before
this, lending the GPU meant stopping vLLM (a ~4-5 minute cold start to get it back). Now the
same vLLM process keeps serving:

| | stop vLLM + small fallback model | experts in host RAM | **host RAM + 5.3 GiB expert cache** | normal (all on GPU) |
|---|---|---|---|---|
| switch to low-VRAM mode | ~67 s | 8 s | **6.6 s** | — |
| GPU freed for the borrower | ~16 GB | ~22 GB | **15.6 GB** | — |
| chat speed, 1 / 4 streams | ~45 t/s, one request at a time | 37 / 67 t/s | **121 / 280 t/s** | 177 / 532 t/s |
| session throughput (mixed multi-turn load) | — | ~30 t/s | **~100 t/s** | 170 t/s |
| prefill | — | 0.7-1.2k t/s | **~3.7k t/s** (staged) | 11k t/s |
| back to normal | ~310 s of errors | ~2 s | **~2 s** | — |

Normal mode is unchanged (same speed, all experts on the GPU); the cache only exists while the
GPU is lent out. Everything here is measured on one machine (RTX Pro 4500 32 GB on PCIe Gen4
x16, ~26.7 GB/s host reads); see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for every number,
curve and dead end.

> Status: in daily use on one homelab box against one pinned vLLM build. It leans on vLLM
> internals (below), so expect to re-validate on every vLLM upgrade.

## How it works

```
per MoE layer, per expert tensor (w13, w2, both block scales):

  one virtual address range, rows:
  [ 0 .. 256 )          the layer's own experts      GPU memory (normal) or pinned host RAM (low mode)
  [ 256 .. 256+B )      bank: B hot-expert slots     GPU pages, resizable; a dummy page while unused
  [ 256+B .. 512+B )    staging (optional)           two GPU buffers alternating between layers
```

1. **Layout, built once after the model loads (before CUDA graph capture).** A vLLM *general
   plugin* wraps `Worker.load_model`. vLLM's sleep-mode allocator (`CuMemAllocator`) puts each
   weight segment in its own CUDA VMM allocation, so the expert tensors are **re-mapped, not
   copied**: the same physical memory is mapped again at a new, larger address range with room
   for the bank. The NVFP4 MoE kernel (FlashInfer CUTLASS) is rebuilt around the new tensors.
2. **Remap inside the graph.** Every MoE router gets an `EplbLayerState` (vLLM's expert
   load-balancer hook, which cannot be enabled on one GPU, but whose mapping kernel works fine):
   `expert id -> row` (`256 + slot` if cached, else the expert's own row) is applied inside the
   captured graph, in the same Triton kernel that counts expert use. The host only changes
   tensor contents between steps, so graphs never need re-capturing.
3. **Low-VRAM mode** = the own rows' physical backing is swapped to pinned host memory
   (`cuMemCreate` with `HOST_NUMA`) at the same addresses; misses are read zero-copy over PCIe.
4. **The engine** (a `Worker.execute_model` hook) reads the use counters asynchronously, runs
   **ClassLRU** (decayed use counts in log2 classes, as in upstream llama.cpp's
   `--moe-cache-mib`) for all layers as a few CPU tensor ops, evicts by repointing the map, and
   promotes by copying host rows into free slots with one `cuMemcpyBatchAsync` on a side stream;
   a promoted expert is published only once its copy has finished. Nothing blocks the compute
   stream or the host.
5. **Prefill staging.** Steps bigger than any CUDA graph run eagerly, so a per-layer hook
   copies the *next* layer's non-cached experts into a staging buffer while the current layer
   runs; the router uses a "prefill map" for that call. ~3x faster prefill in low mode.
6. **Live resize.** Bank pages are mapped/unmapped individually (dummy page when unused), so the
   bank can grow/shrink while serving (0.2-0.6 s, measured under load).

## Use

**GPUs smaller than the model** (e.g. 16 GB): add `--cpu-offload-gb 20 --cpu-offload-params experts`; the experts are
created straight in host RAM while the model loads and vLLM starts in cache mode (measured on a 16 GB
emulation: 96 t/s single stream). Walkthrough: [docs/ONBOARDING-RTX-5070-TI.md](docs/ONBOARDING-RTX-5070-TI.md).

**Ampere / Ada (no FP4)**: INT4 W4A16 checkpoints on vLLM's **Marlin** MoE kernel are supported too
([docs/MARLIN.md](docs/MARLIN.md)): the model loads on the GPU, its experts move to host rows at
build, and the bank takes what a ring-fence (`PAPE_GPU_KEEP_FREE_MIB`) leaves. Measured on an
RTX 3090 (PCIe Gen3 x8, driving a desktop): 262k context at ~130 t/s, 512k at ~105-112 t/s, 96-99%
hits. Walkthrough: [docs/ONBOARDING-RTX-3090.md](docs/ONBOARDING-RTX-3090.md).

Requirements (as tested): vLLM `0.1.dev26393` (image
`vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`),
one GPU, and either a ModelOpt **NVFP4** MoE model on the **FlashInfer CUTLASS** MoE backend
(`--enable-sleep-mode` for the VMM allocator) or a compressed-tensors **WNA16** (symmetric INT4)
MoE model on **Marlin**; plus `VLLM_SERVER_DEV_MODE=1` (for `/pause`, `/resume` and
`/collective_rpc`; keep the port private).

Put this directory on the vLLM container's `PYTHONPATH` (the `.dist-info` registers the plugin),
e.g. as a data-only image (`Dockerfile`, `FROM scratch`) mounted as an image volume at `/ext`:

```yaml
environment:
  PYTHONPATH: /ext
  VLLM_SERVER_DEV_MODE: "1"
  PAPE_EXPERT_CACHE_SLOTS: "96"        # bank rows reserved per layer (multiple of 32 with staging)
  PAPE_EXPERT_CACHE_ACTIVE: "80"       # slots backed in cache mode
  PAPE_EXPERT_CACHE_POLICY: classlru
  PAPE_EXPERT_CACHE_BUDGET: "2"        # promotions per layer per step
  PAPE_EXPERT_CACHE_STAGE: "1"         # prefill staging
  PAPE_EXPERT_CACHE_STAGE_MIN: "512"   # tokens per step above which prefill is staged
  # PAPE_EXPERT_CACHE_STAGE_ROWS: "256"  # rows per staging buffer, or auto (= experts the bank can't hold)
  # PAPE_EXPERT_CACHE_STAGE_BUFS: "2"    # 1 halves staging memory (no copy/compute overlap)
  # PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB: "768"  # small GPUs: free memory the boot bank leaves for prefill
  # PAPE_EXPERT_CACHE_HOST_ROWS: "256"   # host rows per layer; < 256 = host pool (RAM only for uncached experts)
volumes:
  - type: image
    source: <registry>/pape-vllm-ext:<immutable tag>
    target: /ext
command: vllm serve ... --enable-sleep-mode
         --worker-extension-cls pape_vllm_ext.extension.PapeExtension
```

Switch profiles between engine steps (the server pauses requests in place, KV cache intact):

```sh
curl -X POST 'localhost:8000/pause?mode=keep&clear_cache=false'
curl -X POST localhost:8000/collective_rpc -d '{"method":"set_expert_profile","args":["cache"]}'
curl -X POST localhost:8000/resume
```

| method (`/collective_rpc`) | |
|---|---|
| `set_expert_profile(full\|offloaded\|cache)` | all on GPU / all in host RAM / host RAM + bank + engine; refuses cleanly if a restore wouldn't fit |
| `expert_offload_status()` | profile, bank size, engine stats (hit rate, promotions, ms/step per phase) |
| `set_bank_slots(n)` | resize the bank to n slots per layer **while serving**, keeping what the engine learned (shrinking keeps each layer's best experts); offloaded + n > 0 starts cache mode; refused in `full` |
| `set_bank_bytes(bytes)` | the largest bank that fits in `bytes` |
| `fit_bank(free_bytes)` | the largest bank that still leaves `free_bytes` (+256 MiB) free on the GPU: the call a GPU arbiter makes |
| `bank_info()`, `ec_check()` | bank size / free memory / engine stats; bookkeeping invariant check (tests) |
| `ec_cache_size(n)` | size change with a clean engine restart (static warm start) |
| `ec_trace(start\|<path>)` | record per-step routing (pickle) for `tools/cache_sim.py` |
| `ec_stage_min(n)`, `ec_counts()`, `ec_status()` | knobs and diagnostics |

Without `PAPE_EXPERT_CACHE_SLOTS` the plugin does nothing and `set_expert_profile` falls back to
the simpler whole-segment offload (`expert_offload.py`: all experts on GPU or all in host RAM).

`tools/cache_sim.py trace.pkl --slots 32,64,96 --budget 2` replays a routing trace through the
same policy code (LRU, SLRU, ClassLRU, LFU-decay, static, Belady bound).

**Bank size limit.** The bank can grow up to `PAPE_EXPERT_CACHE_SLOTS` (reserved at boot). Reserving
more isn't free: every reserved row is a row the MoE kernel sees, and FlashInfer's workspace grows
with it. On a 32 GB card at 262k context, 96 reserved slots (+256 staging rows) fit; 160 ran out of
memory on the first request in normal mode. See issue #1 / #7.

**MoE kernel tactics for host-resident experts.** FlashInfer tunes its CUTLASS MoE tactics with the
weights on the GPU; for experts read from host RAM its pick can be ~20% slower than the best. When
the experts are created in host RAM at boot (small GPUs), the extension times the candidates on that
machine and pins the fastest before graph capture (`PAPE_EXPERT_CACHE_AUTO_TACTICS=0` turns it off;
`PAPE_EXPERT_CACHE_TACTICS` pins a table by hand). Normal boots don't pin: a host-friendly table cost
15-18% at 4 streams with the experts on the GPU.

**Host pool: RAM only for the experts that don't fit** (`PAPE_EXPERT_CACHE_HOST_ROWS=H`, default 256 =
off). Once the bank has filled, each layer's host rows are compacted into H rows: uncached experts,
plus bank residents while there's room. A promotion drops its host copy when free rows run short;
evicting an expert without one copies it back (D2H, on PCIe's otherwise idle direction) and
publishes the host row when the copy lands. Minimum H = 256 - bank + 6. Measured (16 GB card, 72
slots, seeded traffic): H=220 -> 14.5 GiB of expert RAM, no measurable cost; H=190 -> 12.6 GiB
(−4.1 GiB), −0.6 points of hit rate, throughput unchanged. Shrinking the bank re-compacts the pool
first (and the pool keeps that larger size until the next re-compaction: growing the bank back
doesn't shrink it); profile switches return to 256 rows and the pool comes back once the new bank
fills. `set_host_rows(n)` changes it live. The boot peak is unchanged.

## vLLM internals this depends on

`CuMemAllocator.pointer_to_data` (one VMM allocation per segment, handle slot),
`vllm.utils.vmm_driver`, `EplbLayerState` + `BaseRouter._apply_eplb_mapping`,
`ModelOptNvFp4FusedMoE._build_moe_kernel` (and the fact that the rebuild re-fuses
`w13/w2_weight_scale_2` in place: undone after the rebuild), `MoERunner._forward_impl` called
from the `moe_forward` custom op, `Worker.load_model` / `execute_model`, worker extension
classes, and FlashInfer taking the expert count from the weight tensor's first dimension.
Marlin path: `CompressedTensorsWNA16MoEMethod._setup_kernel`, the `w13/w2_weight` aliases of the
packed tensors, and `fused_marlin_moe` sizing its alignment by `layer.global_num_experts`
(raised to the row count, or bank rows would be dropped).

## Known limits

- The live hit rate is ~5 points below a replay of the same requests through the same policy
  (engine lag of 3-4 steps); the bank is per layer (a shared cross-layer bank blows up
  FlashInfer's workspace); with 352+ rows per layer FlashInfer picks a tactic that is ~20%
  slower for host-resident experts. Details and open items: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).
- Host RAM holds every expert (16.7 GiB here) even while many are cached, unless the host pool is
  on (below). The pool only supports experts created in host RAM at boot (small GPUs) so far; the
  32 GB lease path (aliased rows) refuses it.

## License

Apache-2.0 (same as vLLM).
