# SPDX-License-Identifier: Apache-2.0
"""Small ND cache writes, using the upstream folded-cache row-copy pattern.

Same [page,row] coordinates and explicit view strides as scatter_cache_sk.
Only BF16 width512,1/5/6-row writes are eligible; all other inputs fall back.
Builder contract: valid coordinates are unique, in bounds; padding is [-1,-1].
The caller must retain the original backing tensor and its storage lifetime.
"""
import torch
from vllm.triton_utils import tl, triton

_witnessed = set()


@triton.jit
def _store_small_rows512(cache, slots, values,
                         page_stride: tl.constexpr, row_stride: tl.constexpr,
                         slot_stride: tl.constexpr, value_stride: tl.constexpr,
                         pages: tl.constexpr, block: tl.constexpr,
                         WIDTH: tl.constexpr):
    token = tl.program_id(0)
    page = tl.load(slots+token*slot_stride).to(tl.int64)
    row = tl.load(slots+token*slot_stride+1).to(tl.int64)
    valid = (page >= 0) & (row >= 0) & (page < pages) & (row < block)
    column = tl.arange(0, WIDTH)
    value = tl.load(values+token*value_stride+column, mask=valid, other=0)
    tl.store(cache+page*page_stride+row*row_stride+column, value, mask=valid)


def eligible(cache, slots, values):
    return (cache.device.type == 'npu' and cache.device == slots.device == values.device
            and cache.dtype == values.dtype == torch.bfloat16
            and cache.ndim == 3 and values.ndim == 2
            and tuple(values.shape)[0] in (1, 5, 6)
            and cache.shape[0] > 0 and cache.shape[1] > 1
            and cache.shape[-1] == values.shape[-1] == 512
            and cache.stride(2) == 1 and cache.stride(1) == 512
            and cache.stride(0) >= cache.shape[1]*512
            and values.is_contiguous() and slots.ndim == 2 and slots.shape[1] == 2
            and slots.shape[0] >= values.shape[0] and slots.dtype == torch.int32
            and slots.stride(1) == 1 and slots.stride(0) >= 2)


def try_store(cache, slots, values):
    if not eligible(cache, slots, values):
        return False
    _store_small_rows512[(values.shape[0],)](cache, slots, values,
        cache.stride(0), cache.stride(1), slots.stride(0), values.stride(0),
        cache.shape[0], cache.shape[1], 512)
    return True


def store_if_dense(cache, slots, values, *, get_format=None):
    """Production boundary: retain the original path for non-ND tensors."""
    if not eligible(cache, slots, values):
        return False
    if get_format is None:
        import torch_npu
        get_format = torch_npu.get_npu_format
    if get_format(cache) not in (0, 2) or get_format(values) not in (0, 2):
        return False
    assert try_store(cache, slots, values)
    key = values.shape[0]
    if key not in _witnessed:
        _witnessed.add(key)
        print('Native small-row cache writes: '+str(dict(rows=key,
            cache_shape=list(cache.shape), cache_stride=list(cache.stride()),
            dtype=str(cache.dtype))), flush=True)
    return True
