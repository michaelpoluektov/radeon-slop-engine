#!/usr/bin/env bash
# Serializes full-model GPU runs on this 24 GiB unified-RAM laptop so parallel
# build/test subagents never contend for iGPU memory simultaneously.
set -euo pipefail
exec flock /tmp/q4_gpu.lock "$@"
