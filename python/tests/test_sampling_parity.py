import torch
from scipy.stats import chisquare

from specdec_py.sampling import speculative_verify_step


def test_speculative_verify_greedy_and_stochastic_parity():
    p = torch.tensor([0.40, 0.25, 0.15, 0.12, 0.08], dtype=torch.float32)
    q = torch.tensor([0.10, 0.50, 0.05, 0.25, 0.10], dtype=torch.float32)
    p_stack = torch.stack([p, p], dim=0)
    q_stack = q.unsqueeze(0)

    # Greedy check
    res = speculative_verify_step(draft_tokens=[3], target_probs=p_stack, draft_probs=q_stack, greedy=True)
    assert res.accepted_draft_count == 0
    assert res.emitted_tokens == [0]

    res_ok = speculative_verify_step(draft_tokens=[0], target_probs=p_stack, draft_probs=q_stack, greedy=True)
    assert res_ok.accepted_draft_count == 1
    assert res_ok.emitted_tokens == [0, 0]

    # Stochastic lossless check via chi-squared over 16,000 draws
    gen = torch.Generator().manual_seed(2026)
    draws = 16_000
    counts = [0] * len(p)
    draft_samples = torch.multinomial(q, num_samples=draws, replacement=True, generator=gen)
    for i in range(draws):
        dt = int(draft_samples[i].item())
        out = speculative_verify_step(
            draft_tokens=[dt],
            target_probs=p_stack,
            draft_probs=q_stack,
            greedy=False,
            generator=gen,
        )
        counts[out.emitted_tokens[0]] += 1

    expected = [draws * float(pi) for pi in p.tolist()]
    stat, p_val = chisquare(counts, f_exp=expected)
    assert p_val > 0.01, f"Distribution mismatch: chi2={stat:.2f}, p={p_val:.4f}"
