#!/usr/bin/env bash
set -euo pipefail

# Production launcher for Swift-Qwen4-35B-A3B (Fused + Custom GPTQ w4) on Nibbler 0.4.12+ (DGX Spark).
# Override any variable below via environment variables or a systemd EnvironmentFile.

NIBBLER_BIN="${NIBBLER_BIN:-/ai/code/projects/qwen4-nibbler-20261219/nibbler-0.4.12/Nibbler-0.4.12-linux-arm64/bin/nibbler}"
NIBBLER_MODELS="${NIBBLER_MODELS:-/ai/code/projects/qwen4-nibbler-20261219/models-swift-gptq}"
NIBBLER_HOST="${NIBBLER_HOST:-0.0.0.0}"
NIBBLER_PORT="${NIBBLER_PORT:-8000}"
NIBBLER_ALIAS="${NIBBLER_ALIAS:-Swift-Qwen4-35B-A3B}"
NIBBLER_CTX="${NIBBLER_CTX:-1048576}"
NIBBLER_SLOTS="${NIBBLER_SLOTS:-8}"
NIBBLER_KV_GIB="${NIBBLER_KV_GIB:-32}"

# SHA-256 of the custom Swift-Qwen4 GPTQ dense-nvfp4 side file (matches tools/swift/dense-nvfp4-swift-gptq.manifest.json).
# Unset or set NIBBLER_W4_FILE=rtn if you want online RTN instead of the calibrated GPTQ side file.
export NIBBLER_W4_SHA256="${NIBBLER_W4_SHA256:-d9631ed1386c3f7886c8cda09e8931e4bb070e7b31bca56a9b29f63535cb7fb8}"

# Optional extra flags (e.g. "--kv-on-demand --prompt-slice-ms 300")
# Split flags without pathname expansion.
read -r -a EXTRA_ARGS <<< "${NIBBLER_EXTRA_ARGS:-}"

exec "$NIBBLER_BIN" \
  --models "$NIBBLER_MODELS" \
  --host "$NIBBLER_HOST" \
  --port "$NIBBLER_PORT" \
  --alias "$NIBBLER_ALIAS" \
  --ctx "$NIBBLER_CTX" \
  --slots "$NIBBLER_SLOTS" \
  --kv-gib "$NIBBLER_KV_GIB" \
  --kv8 \
  --copy-wide 128 \
  --qsa-key16 \
  --allowed-host "*" \
  --trusted-origin "*" \
  "${EXTRA_ARGS[@]}"
