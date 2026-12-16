"""GPU MODE Kernel Submission: Fused Paged GQA Attention (INT4 KV) & W4A16 GEMV."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from specdec_py.triton_kernels.fused_paged_attn_dequant import paged_attn_dequant
from specdec_py.triton_kernels.fused_w4a16_gemv import w4a16_gemv


def custom_kernel(data: Dict[str, torch.Tensor | str | int]) -> torch.Tensor:
    """GPU MODE Popcorn entrypoint supporting both fused INT4 paged GQA attention
    and fused W4A16 decode GEMV tasks.
    """
    task = data.get("task", "paged_attn_int4")
    if task == "w4a16_gemv":
        return w4a16_gemv(
            x=data["x"],  # type: ignore[arg-type]
            packed_w=data["packed_w"],  # type: ignore[arg-type]
            scales=data["scales"],  # type: ignore[arg-type]
            zeros=data["zeros"],  # type: ignore[arg-type]
            group_size=int(data.get("group_size", 128)),
        )

    return paged_attn_dequant(
        q=data["q"],  # type: ignore[arg-type]
        k_cache=data["k_cache"],  # type: ignore[arg-type]
        v_cache=data["v_cache"],  # type: ignore[arg-type]
        k_scales=data["k_scales"],  # type: ignore[arg-type]
        k_zeros=data["k_zeros"],  # type: ignore[arg-type]
        v_scales=data["v_scales"],  # type: ignore[arg-type]
        v_zeros=data["v_zeros"],  # type: ignore[arg-type]
        block_tables=data["block_tables"],  # type: ignore[arg-type]
        seq_lens=data["seq_lens"],  # type: ignore[arg-type]
        dtype="int4",
        group_size=int(data.get("group_size", 16)),
    )
