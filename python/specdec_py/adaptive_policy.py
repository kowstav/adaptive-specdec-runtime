"""Adaptive speculative-decoding policy driven by acceptance rate, queue pressure, and VRAM headroom."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FixedDraftPolicy:
    depth: int

    @property
    def name(self) -> str:
        return f"fixed-k{self.depth}"

    def choose_depth(
        self,
        active_batch: int = 1,
        waiting_queue: int = 0,
        free_kv_fraction: float = 1.0,
        mean_seq_len: float = 128.0,
    ) -> int:
        if free_kv_fraction < 0.04:
            return 0
        return self.depth

    def observe_step(self, accepted_draft: int, drafted: int) -> None:
        return


@dataclass
class AdaptiveDraftPolicy:
    max_depth: int = 6
    ewma_decay: float = 0.20
    ewma_alpha: float = 0.70
    # Relative draft-to-target per-step latency ratio baseline
    draft_to_target_ratio: float = 0.22
    hbm_gbps: float = 2039.0
    peak_tflops: float = 312.0

    @property
    def name(self) -> str:
        return "adaptive"

    @staticmethod
    def expected_emitted_tokens(alpha: float, k: int) -> float:
        total = 0.0
        p = 1.0
        for _ in range(k + 1):
            total += p
            p *= alpha
        return total

    def step_cost(
        self,
        k: int,
        active_batch: int,
        waiting_queue: int,
        mean_seq_len: float,
    ) -> float:
        b = max(active_batch, 1)
        # Parallel verification becomes compute/batch-sensitive as active_batch grows
        verify_cost = 1.0 + 0.015 * b * k + 0.0002 * mean_seq_len
        draft_cost = k * (self.draft_to_target_ratio * (1.0 + 0.01 * b))
        queue_penalty = 1.0 + 0.04 * (waiting_queue / max(b, 1)) * k
        return (verify_cost + draft_cost) * queue_penalty

    def choose_depth(
        self,
        active_batch: int = 1,
        waiting_queue: int = 0,
        free_kv_fraction: float = 1.0,
        mean_seq_len: float = 128.0,
    ) -> int:
        if free_kv_fraction < 0.06:
            return 0
        cap = max(1, self.max_depth // 2) if free_kv_fraction < 0.14 else self.max_depth

        best_k = 0
        best_tps = -1.0
        for k in range(cap + 1):
            exp_tok = self.expected_emitted_tokens(self.ewma_alpha, k)
            cost = self.step_cost(k, active_batch, waiting_queue, mean_seq_len)
            tps = exp_tok / max(cost, 1e-6)
            if tps > best_tps:
                best_tps = tps
                best_k = k
        return best_k

    def observe_step(self, accepted_draft: int, drafted: int) -> None:
        if drafted > 0:
            step_alpha = max(0.05, min(0.98, accepted_draft / drafted))
            self.ewma_alpha = (1.0 - self.ewma_decay) * self.ewma_alpha + self.ewma_decay * step_alpha
