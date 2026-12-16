#!/usr/bin/env python3
"""Run live open-weight parity and adaptive-vs-fixed speculative decoding evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import torch
from specdec_py.adaptive_policy import AdaptiveDraftPolicy, FixedDraftPolicy
from specdec_py.model_runner import SpecDecRuntime

PROMPTS = [
    ("code_binary_search", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n"),
    ("systems_specdec", "Speculative decoding accelerates autoregressive transformer inference by"),
    ("math_derivation", "Consider a finite Markov chain with transition matrix P. The stationary distribution"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-weight parity & adaptive vs fixed specdec eval")
    parser.add_argument("--target-model", default="EleutherAI/pythia-70m")
    parser.add_argument("--draft-model", default="EleutherAI/pythia-14m")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float32", "float16", "bfloat16"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--out-md", default="parity-report.md")
    parser.add_argument("--out-json", default="parity-report.json")
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if args.dtype == "auto":
        dtype = torch.float16 if args.device == "cuda" else torch.float32
    else:
        dtype = dtype_map[args.dtype]
    runtime = SpecDecRuntime(
        target_model_id=args.target_model,
        draft_model_id=args.draft_model,
        device=args.device,
        dtype=dtype,
    )

    rows = []
    for pname, prompt in PROMPTS:
        enc = runtime.tokenizer(prompt, return_tensors="pt").to(runtime.device)
        with torch.inference_mode():
            hf_out = runtime.target_model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=runtime.tokenizer.eos_token_id,
            )
        hf_tokens = hf_out[0, enc["input_ids"].shape[1] :].tolist()

        policies = [
            ("fixed-k0 (target-only)", FixedDraftPolicy(depth=0)),
            ("fixed-k2", FixedDraftPolicy(depth=2)),
            ("fixed-k4", FixedDraftPolicy(depth=4)),
            ("adaptive", AdaptiveDraftPolicy(max_depth=6)),
        ]
        for pol_label, pol in policies:
            stats = runtime.generate(
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                policy=pol,
                temperature=0.0,
            )
            exact_parity = stats.output_tokens == hf_tokens
            if not exact_parity:
                raise AssertionError(f"Parity mismatch for {pname} / {pol_label}!")
            acc_rate = (
                stats.total_accepted_draft / stats.total_drafted
                if stats.total_drafted > 0
                else 0.0
            )
            rows.append(
                {
                    "prompt": pname,
                    "policy": pol_label,
                    "tokens_emitted": len(stats.output_tokens),
                    "verify_steps": stats.verify_steps,
                    "mean_k": round(stats.mean_depth, 2),
                    "accept_rate": round(acc_rate, 3),
                    "tokens_per_verify": round(len(stats.output_tokens) / max(stats.verify_steps, 1), 2),
                    "ttft_ms": round(stats.ttft_ms, 2),
                    "tpot_ms": round(stats.tpot_ms, 2),
                    "exact_parity": exact_parity,
                    "rolled_back_blocks": stats.rolled_back_blocks,
                }
            )

    md_lines = [
        f"# Open-Weight Parity & Speculative Evaluation (`{args.target_model}` + `{args.draft_model}`, `{args.device}`)",
        "",
        "| Prompt | Policy | Emitted | Verify Steps | Mean K | Accept Rate | Toks/Step | Exact HF Parity |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['prompt']}` | `{r['policy']}` | {r['tokens_emitted']} | {r['verify_steps']} | "
            f"{r['mean_k']:.2f} | {r['accept_rate']:.3f} | {r['tokens_per_verify']:.2f} | `{r['exact_parity']}` |"
        )

    Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    Path(args.out_json).write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(f"Verified 100% open-weight parity across {len(rows)} evaluations -> {args.out_md}")


if __name__ == "__main__":
    main()
