"""Single-GPU / CPU open-weight speculative decoding runtime with paged KV tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from .adaptive_policy import AdaptiveDraftPolicy, FixedDraftPolicy
from .sampling import speculative_verify_step


@dataclass
class LogicalPagedKvPool:
    """Tracks physical KV block allocation and speculative rollback for live requests."""

    total_blocks: int
    block_size: int = 16
    free_blocks: List[int] = field(init=False)
    req_tables: Dict[int, List[int]] = field(default_factory=dict)
    rolled_back_blocks: int = 0

    def __post_init__(self) -> None:
        self.free_blocks = list(reversed(range(self.total_blocks)))

    def blocks_needed(self, tokens: int) -> int:
        return 0 if tokens <= 0 else (tokens + self.block_size - 1) // self.block_size

    def ensure_tokens(self, req_id: int, tokens: int) -> None:
        tbl = self.req_tables.setdefault(req_id, [])
        need = self.blocks_needed(tokens)
        while len(tbl) < need:
            if not self.free_blocks:
                raise MemoryError("LogicalPagedKvPool out of blocks")
            tbl.append(self.free_blocks.pop())

    def commit_and_rollback(self, req_id: int, committed_tokens: int) -> int:
        tbl = self.req_tables.get(req_id, [])
        keep = self.blocks_needed(committed_tokens)
        rolled = 0
        while len(tbl) > keep:
            self.free_blocks.append(tbl.pop())
            rolled += 1
        self.rolled_back_blocks += rolled
        return rolled

    def free_request(self, req_id: int) -> None:
        tbl = self.req_tables.pop(req_id, [])
        while tbl:
            self.free_blocks.append(tbl.pop())

    def free_fraction(self) -> float:
        return len(self.free_blocks) / max(self.total_blocks, 1)


def _crop_past_kv(past_kv, keep_len: int):
    if past_kv is None:
        return None
    if hasattr(past_kv, "get_seq_length") and hasattr(past_kv, "crop"):
        cur_len = int(past_kv.get_seq_length())
        if keep_len >= cur_len:
            return past_kv
        delta = cur_len - keep_len
        try:
            past_kv.crop(-delta)
        except ValueError:
            past_kv.crop(keep_len)
        return past_kv
    if hasattr(past_kv, "crop"):
        past_kv.crop(keep_len)
        return past_kv
    return tuple((k[:, :, :keep_len, :], v[:, :, :keep_len, :]) for (k, v) in past_kv)


def _logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.softmax(logits.float(), dim=-1)
    return torch.softmax(logits.float() / temperature, dim=-1)


@dataclass
class GenerationStats:
    text: str
    output_tokens: List[int]
    ttft_ms: float
    total_ms: float
    tpot_ms: float
    verify_steps: int
    total_drafted: int
    total_accepted_draft: int
    mean_depth: float
    rolled_back_blocks: int


class SpecDecRuntime:
    """Serves an open-weight target + draft causal LM pair with paged KV tracking."""

    def __init__(
        self,
        target_model_id: str = "EleutherAI/pythia-70m",
        draft_model_id: str = "EleutherAI/pythia-14m",
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        total_kv_blocks: int = 512,
        block_size: int = 16,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32

        self.device = torch.device(device)
        self.dtype = dtype
        self.target_model_id = target_model_id
        self.draft_model_id = draft_model_id

        self.tokenizer = AutoTokenizer.from_pretrained(target_model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.target_model = AutoModelForCausalLM.from_pretrained(
            target_model_id, torch_dtype=dtype
        ).to(self.device)
        self.target_model.eval()

        self.draft_model = AutoModelForCausalLM.from_pretrained(
            draft_model_id, torch_dtype=dtype
        ).to(self.device)
        self.draft_model.eval()

        self.kv_pool = LogicalPagedKvPool(total_blocks=total_kv_blocks, block_size=block_size)
        self._next_req_id = 1

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        policy: Optional[AdaptiveDraftPolicy | FixedDraftPolicy] = None,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        waiting_queue: int = 0,
    ) -> GenerationStats:
        if policy is None:
            policy = AdaptiveDraftPolicy(max_depth=5)

        greedy = temperature <= 0.0
        gen = None
        if not greedy and seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(seed)

        req_id = self._next_req_id
        self._next_req_id += 1

        prompt_ids = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.device)
        prompt_len = int(prompt_ids.shape[1])

        t_start = time.perf_counter()
        self.kv_pool.ensure_tokens(req_id, prompt_len)

        # Prefill target model cleanly
        t_prefill = self.target_model(input_ids=prompt_ids, use_cache=True)
        target_kv = t_prefill.past_key_values
        p0 = _logits_to_probs(t_prefill.logits[0, -1], temperature)
        if greedy:
            first_tok = int(torch.argmax(p0).item())
        else:
            first_tok = int(torch.multinomial(p0, num_samples=1, generator=gen).item())
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        output_tokens: List[int] = [first_tok]
        committed_all: List[int] = prompt_ids[0].tolist() + [first_tok]
        kv_len = prompt_len  # target_kv stores prompt_ids (committed_all[:-1])
        last_token = first_tok

        # Prefill draft model over prompt_ids to stay aligned at kv_len
        d_prefill = self.draft_model(input_ids=prompt_ids, use_cache=True)
        draft_kv = d_prefill.past_key_values
        draft_kv_len = prompt_len

        verify_steps = 0
        total_drafted = 0
        total_accepted = 0
        depth_sum = 0

        try:
            while len(output_tokens) < max_new_tokens:
                remaining = max_new_tokens - len(output_tokens)
                k = policy.choose_depth(
                    active_batch=1,
                    waiting_queue=waiting_queue,
                    free_kv_fraction=self.kv_pool.free_fraction(),
                    mean_seq_len=float(len(committed_all)),
                )
                k = min(k, max(remaining - 1, 0))
                depth_sum += k
                verify_steps += 1

                self.kv_pool.ensure_tokens(req_id, len(committed_all) + k + 1)

                draft_tokens: List[int] = []
                draft_probs_list: List[torch.Tensor] = []

                if k > 0:
                    # Catch up draft KV if previous iteration accepted all K and emitted a bonus token
                    if draft_kv_len < kv_len:
                        catch_ids = torch.tensor(
                            [committed_all[draft_kv_len:kv_len]],
                            dtype=torch.long,
                            device=self.device,
                        )
                        catch_out = self.draft_model(
                            input_ids=catch_ids,
                            past_key_values=draft_kv,
                            use_cache=True,
                        )
                        draft_kv = catch_out.past_key_values
                        draft_kv_len = kv_len

                    cur_tok = last_token
                    for _ in range(k):
                        d_in = torch.tensor([[cur_tok]], dtype=torch.long, device=self.device)
                        d_out = self.draft_model(
                            input_ids=d_in,
                            past_key_values=draft_kv,
                            use_cache=True,
                        )
                        draft_kv = d_out.past_key_values
                        draft_kv_len += 1
                        q_probs = _logits_to_probs(d_out.logits[0, -1], temperature)
                        if greedy:
                            dtok = int(torch.argmax(q_probs).item())
                        else:
                            dtok = int(torch.multinomial(q_probs, num_samples=1, generator=gen).item())
                        draft_tokens.append(dtok)
                        draft_probs_list.append(q_probs)
                        cur_tok = dtok

                # Single batched target verify pass over [last_token, d0, ..., d_{k-1}]
                cand_ids = torch.tensor(
                    [[last_token] + draft_tokens], dtype=torch.long, device=self.device
                )
                t_out = self.target_model(
                    input_ids=cand_ids,
                    past_key_values=target_kv,
                    use_cache=True,
                )
                target_kv = t_out.past_key_values

                target_probs = _logits_to_probs(t_out.logits[0, : k + 1], temperature)
                draft_probs_t = torch.stack(draft_probs_list, dim=0) if k > 0 else None

                res = speculative_verify_step(
                    draft_tokens=draft_tokens,
                    target_probs=target_probs,
                    draft_probs=draft_probs_t,
                    greedy=greedy,
                    generator=gen,
                )

                emitted = res.emitted_tokens[:remaining]
                acc = min(res.accepted_draft_count, max(len(emitted) - 1, 0))

                output_tokens.extend(emitted)
                committed_all.extend(emitted)
                total_drafted += k
                total_accepted += acc
                policy.observe_step(acc, k)

                # Synchronize both KV caches to committed_all[:-1]
                new_kv_len = kv_len + len(emitted)
                if len(emitted) < k + 1:
                    target_kv = _crop_past_kv(target_kv, new_kv_len)
                if draft_kv_len > new_kv_len:
                    draft_kv = _crop_past_kv(draft_kv, new_kv_len)
                    draft_kv_len = new_kv_len
                kv_len = new_kv_len
                last_token = output_tokens[-1]
                self.kv_pool.commit_and_rollback(req_id, len(committed_all))
        finally:
            self.kv_pool.free_request(req_id)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        tpot_ms = (
            max(total_ms - ttft_ms, 0.0) / max(len(output_tokens) - 1, 1)
            if len(output_tokens) > 1
            else 0.0
        )
        text = self.tokenizer.decode(output_tokens, skip_special_tokens=True)
        return GenerationStats(
            text=text,
            output_tokens=output_tokens,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tpot_ms=tpot_ms,
            verify_steps=verify_steps,
            total_drafted=total_drafted,
            total_accepted_draft=total_accepted,
            mean_depth=(depth_sum / verify_steps) if verify_steps > 0 else 0.0,
            rolled_back_blocks=self.kv_pool.rolled_back_blocks,
        )
