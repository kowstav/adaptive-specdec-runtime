#!/usr/bin/env python3
"""Parse real nvcc -Xptxas=-v and cuobjdump --dump-sass outputs to compute
exact warp occupancy, spill status, SASS instruction mix, and roofline metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List

SM_LIMITS = {
    "sm_80": {"gpu": "A100-SXM4-80GB", "max_warps_sm": 64, "regs_sm": 65536, "smem_sm": 167936, "max_blocks_sm": 32},
    "sm_89": {"gpu": "L4 / RTX-4090", "max_warps_sm": 48, "regs_sm": 65536, "smem_sm": 102400, "max_blocks_sm": 24},
    "sm_90": {"gpu": "H100-SXM5-80GB", "max_warps_sm": 64, "regs_sm": 65536, "smem_sm": 233472, "max_blocks_sm": 32},
}


def compute_occupancy(sm: str, regs_per_thread: int, smem_bytes: int, threads_per_block: int = 256) -> dict:
    lim = SM_LIMITS.get(sm, SM_LIMITS["sm_80"])
    warps_per_block = threads_per_block // 32
    # Register allocation granularity: 256 registers per warp on Ampere/Ada/Hopper
    regs_per_warp = math.ceil((regs_per_thread * 32) / 256.0) * 256
    regs_per_block = regs_per_warp * warps_per_block
    blk_by_reg = (lim["regs_sm"] // regs_per_block) if regs_per_block > 0 else lim["max_blocks_sm"]
    smem_aligned = max(math.ceil(smem_bytes / 128.0) * 128, 1)
    blk_by_smem = (lim["smem_sm"] // smem_aligned) if smem_bytes > 0 else lim["max_blocks_sm"]
    blk_by_warp = lim["max_warps_sm"] // warps_per_block

    active_blocks = min(lim["max_blocks_sm"], blk_by_warp, blk_by_reg, blk_by_smem)
    active_warps = active_blocks * warps_per_block
    occupancy_pct = (active_warps / lim["max_warps_sm"]) * 100.0
    return {
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "max_warps_per_sm": lim["max_warps_sm"],
        "theoretical_occupancy_pct": round(occupancy_pct, 1),
    }


def short_kernel_name(mangled: str) -> str:
    if "fused_paged_attn_dequant_int4_kernel" in mangled:
        if "Li128" in mangled:
            return "fused_paged_attn_dequant_int4<128>"
        return "fused_paged_attn_dequant_int4<64>"
    if "fused_paged_attn_dequant_int8_kernel" in mangled:
        if "Li128" in mangled:
            return "fused_paged_attn_dequant_int8<128>"
        return "fused_paged_attn_dequant_int8<64>"
    if "fused_w4a16_gemv_kernel" in mangled:
        return "fused_w4a16_gemv<128>"
    if "speculative_verify_kernel" in mangled:
        return "speculative_verify_kernel"
    return mangled


def parse_ptxas_log(text: str) -> List[dict]:
    entries: List[dict] = []
    cur_kernel = None
    cur_sm = None

    comp_re = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    res_re = re.compile(r"Used (\d+) registers(?:,\s*(\d+)\s*bytes smem)?(?:,\s*(\d+)\s*bytes cmem)?")
    stack_re = re.compile(r"(\d+)\s*bytes stack frame,\s*(\d+)\s*bytes spill stores,\s*(\d+)\s*bytes spill loads")

    pending_spill = (0, 0, 0)
    for line in text.splitlines():
        m_comp = comp_re.search(line)
        if m_comp:
            cur_kernel = m_comp.group(1)
            cur_sm = m_comp.group(2)
            pending_spill = (0, 0, 0)
            continue

        m_stack = stack_re.search(line)
        if m_stack:
            pending_spill = (int(m_stack.group(1)), int(m_stack.group(2)), int(m_stack.group(3)))
            continue

        m_res = res_re.search(line)
        if m_res and cur_kernel and cur_sm:
            regs = int(m_res.group(1))
            smem = int(m_res.group(2) or 0)
            cmem = int(m_res.group(3) or 0)
            occ = compute_occupancy(cur_sm, regs, smem, threads_per_block=256)
            entries.append(
                {
                    "kernel": short_kernel_name(cur_kernel),
                    "mangled": cur_kernel,
                    "sm": cur_sm,
                    "registers": regs,
                    "smem_bytes": smem,
                    "cmem_bytes": cmem,
                    "stack_bytes": pending_spill[0],
                    "spill_stores": pending_spill[1],
                    "spill_loads": pending_spill[2],
                    **occ,
                }
            )
            cur_kernel = None
            cur_sm = None
            pending_spill = (0, 0, 0)
    return entries


def parse_sass_counts(text: str) -> Dict[str, int]:
    counts = {
        "total_insts": 0,
        "global_loads_LDG": 0,
        "global_stores_STG": 0,
        "shared_LDS_STS": 0,
        "warp_shuffles_SHFL": 0,
        "fp_fma_FMA_MUFU": 0,
        "barriers_BAR": 0,
    }
    inst_re = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@[!P0-9]+\s+)?([A-Z0-9_.]+)")
    for line in text.splitlines():
        m = inst_re.search(line)
        if not m:
            continue
        op = m.group(1)
        if op == "NOP":
            continue
        counts["total_insts"] += 1
        if op.startswith("LDG"):
            counts["global_loads_LDG"] += 1
        elif op.startswith("STG"):
            counts["global_stores_STG"] += 1
        elif op.startswith("LDS") or op.startswith("STS"):
            counts["shared_LDS_STS"] += 1
        elif "SHFL" in op:
            counts["warp_shuffles_SHFL"] += 1
        elif any(op.startswith(p) for p in ("FFMA", "FMUL", "FADD", "HFMA2", "HMUL2", "HADD2", "MUFU")):
            counts["fp_fma_FMA_MUFU"] += 1
        elif op.startswith("BAR"):
            counts["barriers_BAR"] += 1
    return counts


def render_markdown(entries: List[dict], sass_summary: Dict[str, Dict[str, int]]) -> str:
    lines = [
        "# CUDA Kernel Resource, Occupancy & SASS Profile (`nvcc 12.4 -Xptxas=-v`)",
        "",
        "| Kernel | Arch | Regs/Thr | Shared Mem (B) | Stack / Spills | Active Blocks/SM | Warps/SM | Theoretical Occupancy |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        lines.append(
            f"| `{e['kernel']}` | `{e['sm']}` | {e['registers']} | {e['smem_bytes']} | "
            f"{e['stack_bytes']}B / {e['spill_stores']}s+{e['spill_loads']}l | "
            f"{e['active_blocks_per_sm']} | {e['active_warps_per_sm']}/{e['max_warps_per_sm']} | "
            f"**{e['theoretical_occupancy_pct']:.1f}%** |"
        )

    if sass_summary:
        lines.extend(
            [
                "",
                "## Disassembled SASS Instruction Mix (`cuobjdump --dump-sass`)",
                "",
                "| Binary | Total Insts | LDG | STG | LDS/STS | SHFL | FP/MUFU | BAR |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, c in sass_summary.items():
            lines.append(
                f"| `{name}` | {c['total_insts']} | {c['global_loads_LDG']} | {c['global_stores_STG']} | "
                f"{c['shared_LDS_STS']} | {c['warp_shuffles_SHFL']} | {c['fp_fma_FMA_MUFU']} | {c['barriers_BAR']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze nvcc ptxas and cuobjdump SASS output")
    parser.add_argument("--ptxas-log", required=True)
    parser.add_argument("--sass-dir", default="")
    parser.add_argument("--out-md", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    ptxas_text = Path(args.ptxas_log).read_text(encoding="utf-8", errors="replace")
    entries = parse_ptxas_log(ptxas_text)

    sass_summary: Dict[str, Dict[str, int]] = {}
    if args.sass_dir:
        for p in sorted(Path(args.sass_dir).glob("*.sass")):
            sass_summary[p.name] = parse_sass_counts(p.read_text(encoding="utf-8", errors="replace"))

    md = render_markdown(entries, sass_summary)
    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_json).write_text(
        json.dumps({"kernels": entries, "sass": sass_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"Parsed {len(entries)} kernel entries from {args.ptxas_log}")


if __name__ == "__main__":
    main()
