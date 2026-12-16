import torch

from specdec_py.adaptive_policy import AdaptiveDraftPolicy, FixedDraftPolicy
from specdec_py.model_runner import SpecDecRuntime


def test_open_weight_pythia_exact_parity():
    runtime = SpecDecRuntime(
        target_model_id="EleutherAI/pythia-70m",
        draft_model_id="EleutherAI/pythia-14m",
        device="cpu",
        dtype=torch.float32,
        total_kv_blocks=256,
        block_size=16,
    )

    prompts = [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n",
        "In computer architecture, speculative decoding preserves target distributions because",
    ]

    for prompt in prompts:
        enc = runtime.tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            hf_out = runtime.target_model.generate(
                **enc,
                max_new_tokens=24,
                do_sample=False,
                use_cache=True,
                pad_token_id=runtime.tokenizer.eos_token_id,
            )
        hf_tokens = hf_out[0, enc["input_ids"].shape[1] :].tolist()

        res_target = runtime.generate(
            prompt, max_new_tokens=24, policy=FixedDraftPolicy(depth=0), temperature=0.0
        )
        res_fixed = runtime.generate(
            prompt, max_new_tokens=24, policy=FixedDraftPolicy(depth=4), temperature=0.0
        )
        res_adaptive = runtime.generate(
            prompt, max_new_tokens=24, policy=AdaptiveDraftPolicy(max_depth=5), temperature=0.0
        )

        assert res_target.output_tokens == hf_tokens
        assert res_fixed.output_tokens == hf_tokens
        assert res_adaptive.output_tokens == hf_tokens
        assert runtime.kv_pool.free_fraction() == 1.0
