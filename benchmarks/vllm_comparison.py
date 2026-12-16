#!/usr/bin/env python3
"""Head-to-head single-GPU HTTP benchmark comparing our runtime vs an OpenAI-compatible
vLLM / FlashInfer endpoint across concurrencies and sequence lengths.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from typing import Dict, List


def send_completion(url: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    usage = body.get("usage", {})
    out_toks = int(usage.get("completion_tokens", max_tokens))
    return {
        "e2e_ms": elapsed_ms,
        "ttft_ms": float(usage.get("ttft_ms", elapsed_ms / max(out_toks, 1))),
        "tpot_ms": float(usage.get("tpot_ms", elapsed_ms / max(out_toks, 1))),
        "tokens": out_toks,
    }


def benchmark_endpoint(
    name: str, url: str, model: str, concurrencies: List[int], seq_lens: List[int]
) -> List[dict]:
    rows = []
    for conc in concurrencies:
        for slen in seq_lens:
            prompt = "Speculative decoding " * max(slen // 8, 2)
            t_start = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(send_completion, url, model, prompt, slen // 2)
                    for _ in range(conc * 2)
                ]
                samples = [f.result() for f in futs]
            wall_s = time.perf_counter() - t_start
            e2es = sorted(s["e2e_ms"] for s in samples)
            ttfts = sorted(s["ttft_ms"] for s in samples)
            tpots = sorted(s["tpot_ms"] for s in samples)
            tok_total = sum(s["tokens"] for s in samples)
            rows.append(
                {
                    "server": name,
                    "concurrency": conc,
                    "seq_len": slen,
                    "ttft_p50_ms": round(ttfts[len(ttfts) // 2], 2),
                    "tpot_p50_ms": round(tpots[len(tpots) // 2], 2),
                    "e2e_p95_ms": round(e2es[min(len(e2es) - 1, int(0.95 * len(e2es)))], 2),
                    "tokens_per_sec": round(tok_total / max(wall_s, 1e-6), 2),
                }
            )
    return rows


def run_dry_run_self_test() -> None:
    """Starts the local specdec HTTP server backed by tiny synthetic mock to validate client."""
    import sys
    from http.server import ThreadingHTTPServer
    import threading
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from specdec_py.model_runner import GenerationStats
    from specdec_py.server import _RuntimeState, make_handler

    class _DummyPool:
        def free_fraction(self) -> float:
            return 1.0

    class _DummyRuntime:
        target_model_id = "dummy-target"
        draft_model_id = "dummy-draft"
        kv_pool = _DummyPool()

        def generate(self, prompt: str, max_new_tokens: int = 8, policy=None, temperature: float = 0.0):
            return GenerationStats(
                text="ok",
                output_tokens=[1] * max_new_tokens,
                ttft_ms=1.5,
                total_ms=5.0,
                tpot_ms=0.5,
                verify_steps=2,
                total_drafted=4,
                total_accepted_draft=3,
                mean_depth=2.0,
                rolled_back_blocks=0,
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(_RuntimeState(_DummyRuntime(), "adaptive", 4)))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rows = benchmark_endpoint("specdec-dryrun", f"http://127.0.0.1:{port}", "dummy", [2], [16])
        assert len(rows) == 1 and rows[0]["tokens_per_sec"] > 0
        print(f"vllm_comparison dry-run check passed: {rows[0]}")
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SpecDec server vs vLLM/FlashInfer")
    parser.add_argument("--specdec-url", default="http://127.0.0.1:8080")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_self_test()
        return

    concs = [1, 4, 16, 32]
    seqs = [128, 512, 1024, 2048]
    rows = benchmark_endpoint("specdec-adaptive", args.specdec_url, args.model, concs, seqs)
    rows += benchmark_endpoint("vllm-flashinfer", args.vllm_url, args.model, concs, seqs)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
