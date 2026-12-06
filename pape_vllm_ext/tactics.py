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
