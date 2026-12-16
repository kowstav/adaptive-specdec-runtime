#!/usr/bin/env bash
set -euo pipefail

# Turnkey Nsight Systems (nsys) timeline harness for kernel-launch overhead and CUDA graphs.
if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys (Nsight Systems) not found in PATH. Run on a CUDA GPU machine." >&2
  exit 1
fi

OUT_DIR="${1:-artifacts/nsys}"
mkdir -p "${OUT_DIR}"

nsys profile \
  -t cuda,nvtx,osrt \
  --stats=true \
  -o "${OUT_DIR}/specdec_timeline" \
  python3 benchmarks/run_parity_and_bench.py --device cuda --max-new-tokens 64
