#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyOutcome {
    pub emitted_tokens: Vec<usize>,
    pub accepted_draft_count: usize,
}

fn sample_categorical(probs: &[f32], u: f32) -> usize {
    let mut cdf = 0.0f32;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            cdf += p;
            if u <= cdf {
                return idx;
            }
        }
    }
    last_nonzero
}

fn argmax_prob(probs: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = probs.first().copied().unwrap_or(0.0);
    for (idx, &p) in probs.iter().enumerate().skip(1) {
        if p > best_val {
            best_val = p;
            best_idx = idx;
        }
    }
    best_idx
}

/// Lossless Leviathan/Chen speculative verification preserving exact target-model
/// output distribution in both greedy and stochastic modes.
pub fn verify_speculative_step(
    draft_tokens: &[usize],
    target_probs: &[Vec<f32>],
    draft_probs: &[Vec<f32>],
    uniform_accept: &[f32],
    uniform_res: &[f32],
    uniform_bonus: f32,
    greedy: bool,
) -> VerifyOutcome {
    let k = draft_tokens.len();
    assert_eq!(target_probs.len(), k + 1, "need K+1 target distributions");
    if !greedy {
        assert_eq!(draft_probs.len(), k);
        assert_eq!(uniform_accept.len(), k);
        assert_eq!(uniform_res.len(), k);
    }

    let mut emitted = Vec::with_capacity(k + 1);
    for t in 0..k {
        let p = &target_probs[t];
        let tok = draft_tokens[t];

        if greedy {
            let target_tok = argmax_prob(p);
            if tok == target_tok {
                emitted.push(tok);
            } else {
                emitted.push(target_tok);
                return VerifyOutcome {
                    accepted_draft_count: t,
                    emitted_tokens: emitted,
                };
            }
        } else {
            let q = &draft_probs[t];
            let pt = p[tok];
            let qt = q[tok].max(1e-9);
            let alpha = (pt / qt).min(1.0);
            if uniform_accept[t] <= alpha {
                emitted.push(tok);
            } else {
                let mut residual = vec![0.0f32; p.len()];
                let mut res_sum = 0.0f32;
                for v in 0..p.len() {
                    let d = (p[v] - q[v]).max(0.0);
                    residual[v] = d;
                    res_sum += d;
                }
                let corrected = if res_sum > 1e-9 {
                    let inv = 1.0 / res_sum;
                    for r in &mut residual {
                        *r *= inv;
                    }
                    sample_categorical(&residual, uniform_res[t])
                } else {
                    sample_categorical(p, uniform_res[t])
                };
                emitted.push(corrected);
                return VerifyOutcome {
                    accepted_draft_count: t,
                    emitted_tokens: emitted,
                };
            }
        }
    }

    let bonus = if greedy {
        argmax_prob(&target_probs[k])
    } else {
        sample_categorical(&target_probs[k], uniform_bonus)
    };
    emitted.push(bonus);
    VerifyOutcome {
        accepted_draft_count: k,
        emitted_tokens: emitted,
    }
}
