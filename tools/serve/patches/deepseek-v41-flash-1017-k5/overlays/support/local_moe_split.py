"""Copy only a rank's one-row shard; no cached buffers or arithmetic changes."""
import os

import torch


ENABLED = os.environ.get('R7_LOCAL_MOE_SPLIT') == '1'


def local_token_slice(tensor, rank):
    """Value-equivalent to zero-pad to eight, then take one of eight rows.

    The caller checks the small-row TP8/DP1 contract. Own storage is required:
    shared experts may still read the original input on another stream.
    """
    if rank < tensor.shape[0]:
        return tensor.narrow(0, rank, 1).clone(memory_format=torch.contiguous_format)
    return tensor.new_zeros((1, *tensor.shape[1:]))
