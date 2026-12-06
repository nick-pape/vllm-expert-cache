#!/usr/bin/env bash
# Qwen4-35B-A3B W4A16 (AutoRound) on an RTX 3090 in cache mode: experts in host RAM, a bank of
# hot experts sized to what the ring-fence leaves, large KV. docs/MARLIN.md,
# docs/ONBOARDING-RTX-3090.md (measured 2026-12-06).
#
#   ./tools/launch_3090_marlin.sh                                       # 262k, MTP on (recommended)
#   MTP=0 CTX=262144 KVMEM=3300000000 ./tools/launch_3090_marlin.sh     # 262k, MTP off
#   CTX=524288 KVMEM=7300000000 ./tools/launch_3090_marlin.sh           # 512k, MTP on
#   MTP=0 CTX=524288 KVMEM=6600000000 ./tools/launch_3090_marlin.sh     # 512k, MTP off
#
# KVMEM values above are the tested ones (with SEQS=2): KV pools of 306,450 / 271,641 / 567,650 /
# 574,315 tokens. FP8 KV per token is ~13-14 KB with MTP, ~12 KB without (plus a fixed per-sequence
# DeltaNet state). KVMEM must cover CTX or vLLM refuses to start, and names the max length it fits.
#
# Paths (Docker Desktop on Windows, run from Git Bash): the model is in the named volume
# qwen4-models; EXT is this repo. MTP_PATCH (needed with MTP=1) is a host copy of the AutoRound
# repo's vllm-patch/mtp.py: the MTP draft's embedding and lm_head on the meta device, or the draft
# allocates a second 1.9 GiB copy before vLLM swaps in the target's.
set -eu
EXT=${EXT:-$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)}
MTP_PATCH=${MTP_PATCH:-}
CTX=${CTX:-262144}
KVMEM=${KVMEM:-4200000000}
MTP=${MTP:-1}
SEQS=${SEQS:-2}
BATCH=${BATCH:-2048}
KEEP_FREE_MIB=${KEEP_FREE_MIB:-1536}      # left free on the card after the bank: with the ~0.5 GiB desktop, ~2 GiB for Windows
PORT=${PORT:-8017}
IMAGE=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286

SPEC=()
PATCH_MOUNT=()
CAPTURE='[1,2]'
if [ "$MTP" = 1 ]; then
  SPEC=(--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}')
  CAPTURE='[1,2,3,4]'                     # must cover SEQS x (1 + MTP tokens)
  [ -n "$MTP_PATCH" ] || { echo "set MTP_PATCH to the AutoRound repo's vllm-patch/mtp.py (host path)" >&2; exit 1; }
  PATCH_MOUNT=(-v "$MTP_PATCH":/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia/mtp.py:ro)
fi

docker rm -f qwen4 >/dev/null 2>&1 || true
MSYS_NO_PATHCONV=1 docker run -d --name qwen4 --gpus all --ipc=host --ulimit memlock=-1 -p "$PORT":8000 \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e VLLM_SERVER_DEV_MODE=1 \
  -e VLLM_WSL2_ENABLE_PIN_MEMORY=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  -e PYTHONPATH=/ext \
  -e PAPE_EXPERT_CACHE_SLOTS=256 \
  -e PAPE_EXPERT_CACHE_ACTIVE=256 \
  -e PAPE_EXPERT_CACHE_BOOT_PROFILE=cache \
  -e PAPE_GPU_KEEP_FREE_MIB="$KEEP_FREE_MIB" \
  -e PAPE_EXPERT_CACHE_BOOT_RESERVE_MIB=768 \
  -e PAPE_EXPERT_CACHE_POLICY=classlru -e PAPE_EXPERT_CACHE_BUDGET=2 \
  -v "$EXT":/ext:ro \
  ${PATCH_MOUNT[@]+"${PATCH_MOUNT[@]}"} \
  -v qwen4-models:/models:ro \
  -v vllm-cache:/root/.cache \
  "$IMAGE" \
  /models/Qwen4-35B-A3B-W4A16-AutoRound \
  --served-model-name qwen4 --trust-remote-code \
  --engram-config.disk_offload true \
  --kv-cache-dtype fp8 --kv-cache-memory "$KVMEM" --max-model-len "$CTX" \
  --max-num-seqs "$SEQS" --max-num-batched-tokens "$BATCH" \
  --compilation-config "{\"cudagraph_capture_sizes\":$CAPTURE}" \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --worker-extension-cls pape_vllm_ext.extension.PapeExtension \
  "${SPEC[@]}"

cat <<EOF
starting on :$PORT. Check, in order:
  docker logs qwen4 2>&1 | grep -E 'pape|expert cache'
    'GPU baseline before load', 'layout built: {... backend: marlin_wna16, host_build: True, layers: 40 ...}'
  after the first request: 'bank backed (first step): {... slots: N, free_mib: ~1500+ ...}'
  status: curl -s localhost:$PORT/collective_rpc -H 'Content-Type: application/json' \\
            -d '{"method":"expert_offload_status"}'
EOF
