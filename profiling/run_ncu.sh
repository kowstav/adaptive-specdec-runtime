#!/usr/bin/env bash
set -euo pipefail

# Turnkey Nsight Compute (ncu) profiling harness for single-GPU hosts.
if ! command -v ncu >/dev/null 2>&1; then
  echo "ncu (Nsight Compute) not found in PATH. Run on a CUDA GPU machine." >&2
  exit 1
fi

OUT_DIR="${1:-artifacts/ncu}"
mkdir -p "${OUT_DIR}"

ncu --set full \
  --target-processes all \
  --metrics sm__warps_active.avg.pct_of_peak_sustained_active,\
dram__bytes.sum,\
lts__t_sectors_op_read.sum,\
smsp__inst_executed.sum \
  -o "${OUT_DIR}/specdec_kernels" \
  python3 gpu_mode_submission/eval_harness.py --cuda-bench
