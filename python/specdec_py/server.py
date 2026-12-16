"""OpenAI-compatible single-GPU inference HTTP server wrapping SpecDecRuntime."""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .adaptive_policy import AdaptiveDraftPolicy, FixedDraftPolicy
from .model_runner import SpecDecRuntime


class _RuntimeState:
    def __init__(self, runtime: SpecDecRuntime, mode: str, fixed_k: int) -> None:
        self.runtime = runtime
        self.mode = mode
        self.fixed_k = fixed_k
        self.lock = threading.Lock()
        self.requests_served = 0
        self.total_tokens = 0


def make_handler(state: _RuntimeState):
    class SpecDecHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "target_model": state.runtime.target_model_id,
                        "draft_model": state.runtime.draft_model_id,
                        "mode": state.mode,
                    },
                )
            elif self.path == "/metrics":
                self._send_json(
                    200,
                    {
                        "requests_served": state.requests_served,
                        "total_tokens": state.total_tokens,
                        "kv_free_fraction": state.runtime.kv_pool.free_fraction(),
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/completions":
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            prompt = req.get("prompt", "Hello")
            max_tokens = int(req.get("max_tokens", 32))
            temperature = float(req.get("temperature", 0.0))

            with state.lock:
                policy = (
                    AdaptiveDraftPolicy(max_depth=6)
                    if state.mode == "adaptive"
                    else FixedDraftPolicy(depth=state.fixed_k)
                )
                stats = state.runtime.generate(
                    prompt=prompt,
                    max_new_tokens=max_tokens,
                    policy=policy,
                    temperature=temperature,
                )
                state.requests_served += 1
                state.total_tokens += len(stats.output_tokens)

            self._send_json(
                200,
                {
                    "id": f"cmpl-specdec-{state.requests_served}",
                    "object": "text_completion",
                    "model": state.runtime.target_model_id,
                    "choices": [{"index": 0, "text": stats.text, "finish_reason": "length"}],
                    "usage": {
                        "completion_tokens": len(stats.output_tokens),
                        "ttft_ms": stats.ttft_ms,
                        "tpot_ms": stats.tpot_ms,
                        "mean_draft_depth": stats.mean_depth,
                    },
                },
            )

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return SpecDecHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive Speculative-Decoding HTTP Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--target-model", default="EleutherAI/pythia-70m")
    parser.add_argument("--draft-model", default="EleutherAI/pythia-14m")
    parser.add_argument("--mode", choices=["adaptive", "fixed"], default="adaptive")
    parser.add_argument("--fixed-k", type=int, default=4)
    args = parser.parse_args()

    runtime = SpecDecRuntime(target_model_id=args.target_model, draft_model_id=args.draft_model)
    state = _RuntimeState(runtime, mode=args.mode, fixed_k=args.fixed_k)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(
        f"Serving {args.target_model} + {args.draft_model} ({args.mode}) on http://{args.host}:{args.port}"
    )
    srv.serve_forever()


if __name__ == "__main__":
    main()
