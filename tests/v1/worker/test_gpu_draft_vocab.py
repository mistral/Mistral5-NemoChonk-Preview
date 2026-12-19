# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.online.lm_head import (
    pruned_lm_head_copy,
    refresh_quantized_lm_heads,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

# Not a multiple of the vocab padding, so the head has padded rows.
VOCAB, HIDDEN = 4000, 512
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="fp32 logits use torch.mm(out_dtype)"
)


def _head(seed: int = 0) -> ParallelLMHead:
    head = ParallelLMHead(VOCAB, HIDDEN, disable_tp=True)
    gen = torch.Generator().manual_seed(seed)
    head.weight.data.copy_(torch.randn(head.weight.shape, generator=gen) * 0.02)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return head.to(device, torch.bfloat16)


def _ids(n: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return torch.randperm(VOCAB, generator=gen)[:n].sort().values


@pytest.mark.parametrize(
    "head_dtype", [None, pytest.param(torch.float32, marks=requires_cuda)]
)
def test_pruned_head_masks_full_head(default_vllm_config, dist_init, head_dtype):
    head = _head()
    ids = _ids(700)
    pruned = pruned_lm_head_copy(head, ids)
    logits_processor = LogitsProcessor(VOCAB)
    logits_processor.head_dtype = head_dtype
    hidden = torch.randn(64, HIDDEN, device=head.weight.device, dtype=torch.bfloat16)

    ref = logits_processor(head, hidden)
    out = logits_processor(pruned, hidden)
    assert out.shape == ref.shape == (64, VOCAB)
    assert out.dtype == ref.dtype
    kept = torch.zeros(VOCAB, dtype=torch.bool, device=out.device)
    kept[ids.to(out.device)] = True
    torch.testing.assert_close(out[:, kept], ref[:, kept])
    assert torch.isneginf(out[:, ~kept]).all()
    # Greedy drafts: the argmax of the full head restricted to the list.
    assert torch.equal(out.argmax(-1), ref.masked_fill(~kept, -torch.inf).argmax(-1))
    assert torch.equal(logits_processor.get_top_tokens(pruned, hidden), out.argmax(-1))


def test_refresh_follows_target_update(default_vllm_config, dist_init):
    head = _head()
    drafter = torch.nn.Module()
    drafter.lm_head = pruned_lm_head_copy(head, _ids(300))
    ptr = drafter.lm_head.rows.weight.data_ptr()

    head.weight.data.copy_(_head(seed=1).weight)
    refresh_quantized_lm_heads(drafter)

    assert drafter.lm_head.rows.weight.data_ptr() == ptr
    expected = head.weight[drafter.lm_head.local_ids]
    assert torch.equal(drafter.lm_head.rows.weight, expected)


def test_rejects_out_of_range_ids(default_vllm_config, dist_init):
    with pytest.raises(ValueError, match="token ids"):
        pruned_lm_head_copy(_head(), torch.tensor([0, VOCAB]))
