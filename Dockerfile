# Homelab extensions for vLLM (#208), shipped as a data-only image: the vllm service mounts it
# (compose `type: image`) at /ext, so the 20+ GB vLLM image itself is never rebuilt.
FROM scratch
COPY pape_vllm_ext /pape_vllm_ext
