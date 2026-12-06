# Onboarding: RTX 3090 (24 GB, Ampere)

How to run Qwen4-35B-A3B on an RTX 3090 with this extension, and what to expect. Everything below
was **measured on one machine on 2026-12-06**: an RTX 3090 that also drives the Windows desktop,
Docker Desktop (WSL2 backend), Ryzen 7 2700X, 64 GB DDR4, PCIe **Gen3 x8**. The x8 matters; see
[The card](#the-card).

Ampere has no FP4 or FP8 tensor cores, so the NVFP4 checkpoint the
[5070 Ti guide](ONBOARDING-RTX-5070-TI.md) uses doesn't apply. This guide uses an INT4 W4A16
checkpoint on vLLM's **Marlin** MoE kernel and the extension's Marlin backend ([MARLIN.md](MARLIN.md)).

## Status

| | status |
|---|---|
| cache mode on Marlin (experts in host RAM, hot ones in a GPU bank) | **works**: correct output in all four configs tested, 96-99% hit rates |
| 262k context with MTP (the recommended config) | ~130 t/s prose / ~140 t/s code single stream, card peak 22.7 GiB |
| 512k context | works: ~112 / ~104 t/s with MTP; a 510k-token prompt prefills in 163 s |
| everything on the GPU, no extension | works; 160k without MTP inside the ring-fence (below) |
| PCIe Gen3 **x16** | not measured yet (should halve the cost of each cache miss) |

## The model

**[ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound)**,
revision `996e6ed28691`: compressed-tensors INT4 W4A16 (symmetric, group 128) for the routed experts
*and* attention / DeltaNet projections, BF16 routers/norms/shared experts, Qwen's own FP8 n-gram
(PLE/Engram) table read from disk, MTP layer with group-32 INT4 experts. 19.7 GiB of weights on the
GPU text-only (19.1 GiB without MTP), 15.5 GiB of it routed experts. ~40 GB on disk.

Two things from that repo are needed:

- **`vllm-patch/mtp.py`**, mounted over the image's copy: the MTP draft creates its embedding and
  lm_head on the meta device (vLLM swaps in the target's after load). Without it the draft allocates
  a second 1.9 GiB copy and a 24 GB card runs out of memory. Small diff (`mtp-meta-init.patch`);
  read it before mounting.
- **`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`**: the QSA indexer's prefill scratch defaults to 512 MiB
  and isn't counted at startup.

Image: `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`
(the `:qwen4` build, vLLM `0.1.dev26393+gf247de72b`), the same digest as the other guides.

Download into a **Docker named volume**, not a bind mount from a Windows folder. The n-gram table
is read from disk at random during decode, and Windows-folder mounts are slow:

```bash
docker volume create qwen4-models
docker run --rm -v qwen4-models:/models python:3.11-slim bash -c \
  'pip install -q "huggingface_hub>=0.34" && hf download ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound \
     --revision 996e6ed28691114272ff0939a3dd09e59d9e2841 --local-dir /models/Qwen4-35B-A3B-W4A16-AutoRound'
# copy the MTP patch out to a host path for the bind mount:
docker run --rm -v qwen4-models:/m:ro python:3.11-slim \
  cat /m/Qwen4-35B-A3B-W4A16-AutoRound/vllm-patch/mtp.py > mtp.py
```

## The card

| | RTX 3090 (measured here) | RTX Pro 4500 (the other guides) |
|---|---|---|
| chip | GA102 (Ampere, sm_86) | GB203 (Blackwell, sm_120) |
| memory | 24 GB GDDR6X, 936 GB/s | 32 GB GDDR7, 896 GB/s |
| FP4 / FP8 | no / no (INT4 via Marlin, FP8 KV works) | yes / yes |
| host link (measured) | **6.6 GB/s: PCIe Gen3 x8** | 26.7 GB/s: Gen4 x16 |

The link: an X470 board splits its CPU lanes x8/x8 when the second x16 slot is populated (here by
an unused NIC), so the 3090 ran at **x8**. That's a quarter of the Gen4 x16 link the other numbers
were measured on; each cache miss (one 1.55 MiB expert) costs ~0.23 ms. On x16 (~12-13 GB/s) it
should be ~0.12 ms. The high hit rates below are why x8 still works. Check yours **while generating**
(idle cards drop to gen 1):

```bash
nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.width.max --format=csv
```

Decode is memory-bandwidth-bound and the 3090 has slightly *more* than the 4500, so once the model
fits, Ampere's missing FP4 barely matters: everything-on-the-GPU with MTP measured 135-158 t/s.

## Docker Desktop / WSL2 specifics

- **Pinned memory**: vLLM disables it under WSL2 (`is_pin_memory_available()` is False) although it
  works. Set **`VLLM_WSL2_ENABLE_PIN_MEMORY=1`**. A probe in this image: `cudaHostAlloc` 16 GiB ok,
  `cuMemCreate(HOST_NUMA)` mapped at a device VA ok (read, write, remap at the same VA), 6.6 GB/s.
- **VM memory** (`%UserProfile%\.wslconfig`, `[wsl2] memory=`): cache mode pins the experts
  (15.5 GiB) inside the VM and pinned memory can't be swapped. With `memory=32GB`, `free -g` in the
  container showed 10-11 GiB still available under load; the n-gram table's page cache uses the rest.
  32 GB works, 36 GB is more comfortable.
- **Task Manager's "Shared GPU memory" shows ~15.6 GiB in cache mode. That is not a spill**: it's the
  pinned host memory holding the experts, mapped into the GPU's address space, and it stays flat.
- **A real spill is silent.** When the card runs out of VRAM, WDDM pages GPU allocations to system RAM
  instead of failing, and everything slows ~100x. Seen here: a config that left the desktop ~300 MB
  took **9 minutes** to prefill a ~190k-token prompt that takes 54 s with headroom, at 100% GPU
  utilization. Watch `\GPU Adapter Memory(*)\Shared Usage` (perf counter) or Task Manager: it should
  sit at its idle value plus the pinned experts, and never climb. The NVIDIA Control Panel setting
  "CUDA - Sysmem Fallback Policy: Prefer No Sysmem Fallback" turns this into an OOM instead (whether
  it applies to WSL2 processes wasn't tested).

## The ring-fence

A card that drives a desktop needs room left for Windows. The bank is sized last, to whatever is
free minus **`PAPE_GPU_KEEP_FREE_MIB`**. With 1536 MiB, plus the ~0.5 GiB the desktop holds at idle,
Windows keeps ~2 GiB. Measured card peaks with it: **22.42-22.63 of 24 GiB**, no spill, through
510k-token prefills. (`PAPE_GPU_BUDGET_MIB` also exists, but its baseline already includes vLLM's
~900 MiB CUDA context, so it leaves ~0.9 GiB less than it suggests; see [MARLIN.md](MARLIN.md).)

## Suggested config: cache mode, 262k context, MTP on

[`tools/launch_3090_marlin.sh`](../tools/launch_3090_marlin.sh) (Git Bash; this repo checked out,
the model in the `qwen4-models` volume):

```bash
MTP_PATCH=/c/path/to/mtp.py ./tools/launch_3090_marlin.sh
```

which runs:

```bash
docker run -d --name qwen4 --gpus all --ipc=host --ulimit memlock=-1 -p 8017:8000 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_WSL2_ENABLE_PIN_MEMORY=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  -e PYTHONPATH=/ext \
  -e PAPE_EXPERT_CACHE_SLOTS=256 -e PAPE_EXPERT_CACHE_ACTIVE=256 \
  -e PAPE_EXPERT_CACHE_BOOT_PROFILE=cache \
  -e PAPE_GPU_KEEP_FREE_MIB=1536 -e PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB=768 \
  -e PAPE_EXPERT_CACHE_POLICY=classlru -e PAPE_EXPERT_CACHE_BUDGET=2 \
  -v /path/to/vllm-expert-cache:/ext:ro \
  -v /path/to/mtp.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/mtp.py:ro \
  -v qwen4-models:/models:ro -v vllm-cache:/root/.cache \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/Qwen4-35B-A3B-W4A16-AutoRound --served-model-name qwen4 --trust-remote-code \
  --engram-config.disk_offload true \
  --kv-cache-dtype fp8 --kv-cache-memory 4200000000 --max-model-len 262144 \
  --max-num-seqs 2 --max-num-batched-tokens 2048 \
  --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --worker-extension-cls pape_vllm_ext.extension.PapeExtension \
  --speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
```

Why each choice:

- **No `--cpu-offload-params`**: Marlin experts can't be created on the host at load (the WNA16
  post-processing allocates new tensors), so the whole model loads on the GPU once (19.7 GiB fits),
  then `PAPE_EXPERT_CACHE_BOOT_PROFILE=cache` moves each layer's experts to host rows (~21-28 s).
- **Bank sized by the ring-fence** (`SLOTS=ACTIVE=256` is only the upper bound): the KV cache is
  allocated first, so context is a fixed choice and the bank takes what's left.
- **MTP on**: at both 262k and 512k it beat MTP off by ~30% single stream, even though it costs
  bank slots and touches more experts per step.
- **FP8 KV** (`--kv-cache-dtype fp8`): works on Ampere without a patch; NVFP4 KV doesn't exist here.
- **2 sequences, 2048-token chunks, graphs up to 4 tokens** (= 2 x (1 + 1 MTP)): small activations and
  graphs, more bank. Capture sizes must cover `max-num-seqs x (1 + MTP tokens)`.
- **Vision off** (`--limit-mm-per-prompt` 0): vLLM skips the vision tower (~0.8 GiB).
- **n-gram table on disk** (`--engram-config.disk_offload true`): keeps ~20 GB out of RAM.

## What to expect

All on the 3090 above (Gen3 x8, desktop running). "t/s" = generated tokens/s, 512-token replies,
thinking off, a warm-up pass first; prompts start with a random id so the prefix cache can't help.

| config | context (KV pool) | bank | hit rate | 1 stream prose / code | 2 / 4 requests total | prefill: 8.5k / 68k / 255k | decode at 101k ctx | card peak |
|---|---|---|---|---|---|---|---|---|
| **cache, MTP** | **262k** (306k) | 202 slots, 12.3 GiB | 98.6% | **~125-131 / ~135-146** | 153-208 / ~203 | 1.5k (cold) / 3.2k / 3.2k t/s | 107 t/s | 22.74 GiB* |
| cache, no MTP | 262k (272k) | 224, 13.6 GiB | 99.4% | ~97 / ~99-101 | ~175 / ~171 | 2.2k / 3.5k / 3.6k | 89 t/s | 22.42 GiB |
| cache, MTP | 512k (568k) | 152, 9.3 GiB | 96.2% | ~112 / ~104 | 118-142 / 119-145 | 0.9k (cold) / 2.5k / 3.2k; 510k prompt: 3.1k (163 s) | 88 t/s | 22.63 GiB |
| cache, no MTP | 512k (574k) | 172, 10.5 GiB | 97.9% | ~86 / ~87 | 118-148 / 119-149 | 1.1k / 2.9k / 3.3k | 77 t/s | 22.48 GiB |
| all on GPU, MTP (no extension) | 122k (128k) | - | - | 135 / 158 | 161-227 / 350-407 | 5.8k / - / 5.5-5.8k (106k) | - | 24.1 GiB, **over the ring-fence** |
| all on GPU, no MTP (no extension) | 160k (166k) | - | - | ~98 | - / 289 | 3.5k / - / 3.0k (160k) | - | 22.89 GiB |

\* that run used `PAPE_GPU_BUDGET_MIB=22528` instead of the keep-free ring-fence; with
`PAPE_GPU_KEEP_FREE_MIB=1536` the bank is ~10 slots smaller and the peak ~22.5 GiB.

With `--max-num-seqs 2`, "4 requests" means 2 run and 2 queue (TTFT ~5-9 s). Hit rates are after the
benchmark (a few minutes of mixed prose/code); host-side engine cost was 1.4-2.7 ms per step. Boot:
~4.5-5 min from `docker run` to serving with a warm compile cache (weights 53-86 s, experts to host
21-28 s, graphs), several minutes more the first time.

Quality: arithmetic ("17 * 23" -> 391), a tool call (`get_weather`, Tokyo, celsius) and a thinking-
mode question (bat and ball) were correct in every config. No token-level comparison was run.

Checks after boot:

| check | expected |
|---|---|
| `docker logs qwen4 \| grep -E 'pape\|expert cache'` | `layout built: {'backend': 'marlin_wna16', 'host_build': True, 'layers': 40, 'copied': 160, 'bank_gib': 15.47, ...}`; after the first request `bank backed (first step): {'profile': 'cache', 'slots': N, 'free_mib': ~1600, ...}` |
| `POST /collective_rpc {"method":"expert_offload_status"}` | `"profile": "cache"`, `bank_slots` N > 0, `engine.hit_rate` > 0.95 after a few minutes |
| Task Manager | dedicated GPU memory ~22.5 GiB, shared ~15.6 GiB and flat |

## Tradeoffs

| slider | suggested | turn it to | you gain | you pay |
|---|---|---|---|---|
| **context** (`--max-model-len`, `--kv-cache-memory`) | 262k | 512k (`KVMEM=7300000000`) | 2x context; still ~105-112 t/s | ~50 bank slots: hit rate 98.6 -> 96.2% |
| **MTP** | on | off | ~22 more slots, smaller KV per token | ~30% single-stream speed (measured at 262k and 512k) |
| **ring-fence** (`PAPE_GPU_KEEP_FREE_MIB`) | 1536 | 1024 | ~8 slots | less room for Windows: the cost of too little is a silent spill |
| **concurrency** (`--max-num-seqs`, capture sizes) | 2 | 4 (`[1,2,3,4,6,8]` with MTP) | 4 requests run at once | activations and graphs out of the bank; misses grow with the union of experts per step |
| **PCIe** | as installed | Gen3 **x16** (empty the second x16 slot) | ~2x miss bandwidth | - |
| **cache vs everything on the GPU** | cache | no extension | +4-13% decode (MTP), ~1.8x prefill | context: 122k with MTP is already over the ring-fence; 160k without MTP |

## Without the extension (everything on the GPU)

Fastest at short context: no cache misses, 4096-token prefill chunks. Drop the `PAPE_*` variables,
`PYTHONPATH` and `--worker-extension-cls`:

```bash
docker run -d --name qwen4 --gpus all --ipc=host -p 8017:8000 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v /path/to/mtp.py:/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/mtp.py:ro \
  -v qwen4-models:/models:ro -v vllm-cache:/root/.cache \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /models/Qwen4-35B-A3B-W4A16-AutoRound --served-model-name qwen4 --trust-remote-code \
  --engram-config.disk_offload true \
  --kv-cache-dtype fp8 --kv-cache-memory 2120000000 --max-model-len 163840 \
  --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

That's the **160k, MTP off** row (22.89 GiB peak). With MTP on (`--speculative-config` as above),
`--kv-cache-memory 2000000000 --max-model-len 122880` measured 135/158 t/s but peaked at 24.1 GiB
(~0.4 GiB left free on the card). Inside a 2 GiB ring-fence, MTP all-resident would fit roughly
48-64k (estimated from the measured overheads, not run).
4 sequences need more KV for the same context than 2 (each keeps its own DeltaNet state): 160k
needed 1.95 GiB with 4 sequences.
