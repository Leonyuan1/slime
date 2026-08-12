"""CPU tests for zero-length response alignment in the Megatron loss path."""

from types import SimpleNamespace

import pytest
import torch

from slime.backends.megatron_utils import loss

NUM_GPUS = 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("response_length", "expected_tokens"),
    [(0, []), (2, [12, 13])],
)
def test_response_slices_keep_logits_and_tokens_aligned(monkeypatch, response_length, expected_tokens):
    monkeypatch.setattr(loss.mpu, "get_context_parallel_world_size", lambda: 1)
    args = SimpleNamespace(rollout_temperature=1.0)
    logits = torch.arange(20, dtype=torch.float32).reshape(1, 4, 5)
    tokens = torch.tensor([10, 11, 12, 13])

    [(logits_chunk, tokens_chunk)] = list(
        loss.get_responses(
            logits,
            args=args,
            unconcat_tokens=[tokens],
            total_lengths=[4],
            response_lengths=[response_length],
        )
    )

    assert tokens_chunk.tolist() == expected_tokens
    assert logits_chunk.size(0) == tokens_chunk.size(0) == response_length
