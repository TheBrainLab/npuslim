"""ZeRO-3 world=1 gather must return a copy, not a view of the shard."""

import torch

from npuslim.qad.ste_experts import _gather_full_from_shard


def test_single_rank_gather_returns_copy():
    """In-place slab writes in _effective_all must not touch the parameter.

    With ZeRO-3 world=1 the "all-gather" is just a view of the shard; if the
    caller writes the fake-quantized result back into it, the parameter is
    corrupted and the CopySlices autograd node survives into the next step
    ("Trying to backward through the graph a second time").
    """
    shard = torch.arange(16, dtype=torch.bfloat16)
    full = _gather_full_from_shard(shard, 16, (4, 4))

    assert full.shape == (4, 4)
    assert full.data_ptr() != shard.data_ptr()

    full[0, 0] = -1
    assert shard[0].item() == 0
