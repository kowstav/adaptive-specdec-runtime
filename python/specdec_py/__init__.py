"""Adaptive Speculative-Decoding Inference Runtime (PyTorch + Triton)."""

from .adaptive_policy import AdaptiveDraftPolicy, FixedDraftPolicy
from .sampling import speculative_verify_step

__all__ = [
    "AdaptiveDraftPolicy",
    "FixedDraftPolicy",
    "SpecDecRuntime",
    "speculative_verify_step",
]


def __getattr__(name: str):
    if name == "SpecDecRuntime":
        from .model_runner import SpecDecRuntime

        return SpecDecRuntime
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
