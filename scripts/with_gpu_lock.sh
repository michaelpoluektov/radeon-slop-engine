#!/usr/bin/env bash
# Serializes full-model GPU runs on this 32 GiB UMA laptop (29.02 GiB OS RAM,
# 2.00 GiB BIOS VRAM, 20.00 GiB TTM GTT ceiling) so parallel build/test/bench
# tasks never contend for iGPU memory or thermal budget simultaneously.
set -euo pipefail
exec flock /tmp/q4_gpu.lock "$@"
