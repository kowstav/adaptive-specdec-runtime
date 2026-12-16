"""Lossless speculative verification preserving target-model sampling semantics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class VerifyResult:
    emitted_tokens: List[int]
    accepted_draft_count: int


def speculative_verify_step(
    draft_tokens: List[int],
    target_probs: torch.Tensor,  # [K + 1, V]
    draft_probs: Optional[torch.Tensor] = None,  # [K, V]
    greedy: bool = False,
    generator: Optional[torch.Generator] = None,
    eps: float = 1e-9,
) -> VerifyResult:
    """Verify `K` drafted tokens against `K+1` target probability distributions.

    In greedy mode: accepts `d[t]` iff `d[t] == argmax(target_probs[t])`.
    In stochastic mode: exact Leviathan/Chen rejection sampling:
      accept with probability min(1, p[t, d[t]] / q[t, d[t]]);
      on first rejection, sample replacement from norm(max(0, p[t] - q[t]));
      if all K draft tokens are accepted, sample bonus token from p[K].
    """
    k = len(draft_tokens)
    emitted: List[int] = []

    if greedy:
        for t in range(k):
            target_tok = int(torch.argmax(target_probs[t]).item())
            if draft_tokens[t] == target_tok:
                emitted.append(draft_tokens[t])
            else:
                emitted.append(target_tok)
                return VerifyResult(emitted_tokens=emitted, accepted_draft_count=t)
        bonus_tok = int(torch.argmax(target_probs[k]).item())
        emitted.append(bonus_tok)
        return VerifyResult(emitted_tokens=emitted, accepted_draft_count=k)

    assert draft_probs is not None, "draft_probs required for non-greedy speculative verification"
    device = target_probs.device

    for t in range(k):
        tok = draft_tokens[t]
        p_row = target_probs[t].float()
        q_row = draft_probs[t].float()
        pt = float(p_row[tok].item())
        qt = max(float(q_row[tok].item()), eps)
        alpha = min(1.0, pt / qt)
        u = float(torch.rand((), device=device, generator=generator).item())
        if u <= alpha:
            emitted.append(tok)
        else:
            res = torch.clamp(p_row - q_row, min=0.0)
            res_sum = float(res.sum().item())
            dist = (res / res_sum) if res_sum > eps else p_row
            corrected = int(torch.multinomial(dist, num_samples=1, generator=generator).item())
            emitted.append(corrected)
            return VerifyResult(emitted_tokens=emitted, accepted_draft_count=t)

    bonus = int(torch.multinomial(target_probs[k].float(), num_samples=1, generator=generator).item())
    emitted.append(bonus)
    return VerifyResult(emitted_tokens=emitted, accepted_draft_count=k)
