"""Pin FlashInfer CUTLASS MoE tactics for the cache layout (issue #1).

FlashInfer's autotuner times its tactics with the expert weights in GPU memory. With the experts
in host RAM (cache misses, the `offloaded` profile) a different tactic can be much faster; at
352+ kernel rows the tuner happened to pick one that is ~20% slower for host-resident weights.

`install()` wraps the tuner's `search_cache` (the single lookup every MoE call makes, eager and
during CUDA graph capture): for MoE GEMMs whose weights have more than 256 rows (our layout)
and a token count within the table, it returns the pinned tactic instead of the tuned one.

Table: PAPE_EXPERT_CACHE_TACTICS='{"gemm1": {"2": 12, "8": 12}, "gemm2": {"4": 45}}' (keys are
token buckets; a call with M tokens uses the smallest bucket >= M). `ec_tactic_bench` measures
candidates with the weights where they really live and prints such a table.
"""
from __future__ import annotations

import json
import logging
import os

log = logging.getLogger("pape.tactics")

TABLE: dict[str, dict[int, int]] = {}
FORCE: dict[str, int] = {}          # benchmark override: gemm -> tactic (all buckets)
ENABLED = {"on": True}


def _load_table() -> None:
    raw = os.environ.get("PAPE_EXPERT_CACHE_TACTICS", "")
    if not raw:
        return
    try:
        t = json.loads(raw)
        for gemm, m in t.items():
            TABLE[gemm] = {int(k): int(v) for k, v in m.items()}
        log.warning("pape tactics: pinned %s", TABLE)
    except Exception as e:  # a bad table must not stop vLLM
        log.warning("pape tactics: ignoring PAPE_EXPERT_CACHE_TACTICS (%r)", e)


def _pick(gemm: str, m: int) -> int | None:
    if gemm in FORCE:
        return FORCE[gemm]
    buckets = TABLE.get(gemm)
    if not buckets:
        return None
    for b in sorted(buckets):
        if m <= b:
            return buckets[b]
    return None


def install() -> None:
    try:
        from flashinfer.autotuner.autotuner import AutoTuner
    except Exception:
        return
    if getattr(AutoTuner.search_cache, "_pape", False):
        return
    _load_table()
    orig = AutoTuner.search_cache

    def search_cache(self, custom_op, runners, input_shapes, tuning_config, inputs=None, **kw):
        res = orig(self, custom_op, runners, input_shapes, tuning_config, inputs, **kw)
        if not ENABLED["on"] or "fused_moe::gemm" not in str(custom_op) or getattr(self, "is_tuning_mode", False):
            return res
        try:
            m, rows = int(input_shapes[0][0]), int(input_shapes[1][0])
        except Exception:
            return res
        if rows <= 256:
            return res
        tac = _pick(str(custom_op).rsplit("::", 1)[-1], m)
        if tac is None:
            return res
        hit, runner_id, _, profile = res
        return (True, runner_id, tac, profile)

    search_cache._pape = True
    AutoTuner.search_cache = search_cache


def bench_layer(layer, ms: list[int], cands: list[tuple[str, int]], rows: tuple[int, int], reps: int = 5) -> dict:
    """Time one MoE layer's expert GEMMs per forced tactic, eagerly, routing to rows [lo, hi) of
    the layer's weights (host rows = cache misses, bank rows = hits). Returns {m: {label: ms}}."""
    import torch
    qm = layer.quant_method
    dev = layer.w13_weight.device
    lo, hi = rows
    top_k = 8
    out: dict = {}
    with torch.inference_mode():
        for m in ms:
            x = torch.randn(m, layer.w2_weight.shape[1], device=dev, dtype=torch.bfloat16) * 0.1
            w = torch.full((m, top_k), 1.0 / top_k, device=dev, dtype=torch.float32)
            ids = (torch.stack([torch.randperm(hi - lo, device=dev)[:top_k] for _ in range(m)]) + lo).to(torch.int32)
            res: dict = {}
            for gemm, tac in [(None, None)] + list(cands):
                FORCE.clear()
                if gemm is not None:
                    FORCE[gemm] = tac
                label = "tuned" if gemm is None else f"{gemm}={tac}"
                try:
                    for _ in range(2):
                        qm.apply(layer, x, w, ids, None, None)
                    torch.cuda.synchronize()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(reps):
                        qm.apply(layer, x, w, ids, None, None)
                    b.record()
                    torch.cuda.synchronize()
                    res[label] = a.elapsed_time(b) / reps
                except Exception:
                    torch.cuda.synchronize()
            FORCE.clear()
            out[m] = res
    return out


BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


def bench_points(capture_sizes=None, chunk: int | None = None) -> list[int]:
    """Token counts worth timing for this server: one stream (2 = 1 token + 1 MTP draft), the
    largest CUDA-graph decode step, and the prefill chunk (--max-num-batched-tokens)."""
    pts = {2}
    if capture_sizes:
        pts.add(int(max(capture_sizes)))
    pts.add(int(chunk) if chunk else 256)
    return sorted(pts)


def auto_pin(layer, points: list[int] | None = None, n_gemm1: int = 16,
             gemm2: tuple[int, ...] = (42, 44, 45, 47)) -> dict:
    """Pick MoE tactics for host-resident experts on THIS machine (#1), before graph capture:
    benchmark layer 0 with every expert a cache miss at the server's own token counts
    (`bench_points`: one stream, the largest decode graph, the prefill chunk) and pin the fastest
    tactic per GEMM; each FlashInfer bucket takes the measured point nearest to it (log scale).
    Skipped if PAPE_EXPERT_CACHE_TACTICS is set or PAPE_EXPERT_CACHE_AUTO_TACTICS=0."""
    import math
    import time
    if os.environ.get("PAPE_EXPERT_CACHE_TACTICS") or os.environ.get("PAPE_EXPERT_CACHE_AUTO_TACTICS", "1") == "0":
        return {"skipped": True}
    t0 = time.time()
    points = sorted(set(points or bench_points()))
    cands = [("gemm1", i) for i in range(n_gemm1)] + [("gemm2", i) for i in gemm2]
    res = {}
    for m in points:              # fewer repetitions for big chunks: they are slow and stable
        res.update(bench_layer(layer, [m], cands, (0, 256), reps=5 if m <= 64 else 2))
    best: dict[tuple[int, str], int] = {}
    chosen = {}
    for m in points:
        r = res.get(m, {})
        for gemm in ("gemm1", "gemm2"):
            opts = {k: v for k, v in r.items() if k.startswith(gemm + "=")}
            if not opts:
                continue
            # Pin the measured best unconditionally: this runs before vLLM's warm-up loads the
            # tuner's persisted winners, so "tuned" here is FlashInfer's default, not the tactic
            # the CUDA graphs would otherwise capture (that one can be ~20% slower on host reads).
            k = min(opts, key=opts.get)
            best[(m, gemm)] = int(k.split("=")[1])
            chosen[f"{gemm}@M{m}"] = {"tactic": best[(m, gemm)], "ms": round(opts[k], 3),
                                      "default_ms": round(r["tuned"], 3) if "tuned" in r else None}
    table: dict[str, dict[int, int]] = {}
    for gemm in ("gemm1", "gemm2"):
        ms = [m for m in points if (m, gemm) in best]
        for bk in BUCKETS:
            if ms:
                m = min(ms, key=lambda x: abs(math.log2(x) - math.log2(bk)))
                table.setdefault(gemm, {})[bk] = best[(m, gemm)]
    TABLE.clear()
    TABLE.update(table)
    out = {"points": points, "table": {g: dict(v) for g, v in table.items()}, "chosen": chosen,
           "s": round(time.time() - t0, 1)}
    log.warning("pape tactics: auto-pinned for host-resident experts: %s", out)
    return out
