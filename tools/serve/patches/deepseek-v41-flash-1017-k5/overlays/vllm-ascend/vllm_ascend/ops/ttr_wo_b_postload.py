"""Opt-in BK256 dispatch for DeepSeek V4.1 WO-B projections."""
import os

import torch
import torch_npu
from vllm.utils.torch_utils import direct_register_custom_op
from vllm_ascend.ops.ttr_bf16_cube_client import DirectKernel
from vllm_ascend.ops.ttr_wo_b_dispatch import ROW_TILE, accepts, accepts_weight

CONTRACT_032 = True
TARGETS = frozenset(
    f'{root}.layers.{layer}.self_attn.wo_b'
    for root in ('model', 'language_model.model')
    for layer in range(40)
)
_kernels = {}
_tail_kernels = {}


def tail_binary_config():
    if not CONTRACT_032:
        return None
    binary = os.environ.get('TTR_WOB_TAIL_BINARY')
    sha256 = os.environ.get('TTR_WOB_TAIL_SHA256')
    if bool(binary) != bool(sha256):
        raise ValueError('WO-B variable tiles require both a binary and its SHA-256')
    return (binary, sha256) if binary else None


def preload(device, tail_config=None):
    if device not in _kernels:
        _kernels[device] = DirectKernel(
            os.environ['TTR_WOB_BINARY'], os.environ['TTR_WOB_SHA256'],
            device, wide_tile=True, block_k=256,
        )
    if tail_config is not None and device not in _tail_kernels:
        _tail_kernels[device] = DirectKernel(
            *tail_config, device, wide_tile=True, block_k=256, variable_tiles=True,
        )


def prepare_032(model):
    from vllm_ascend.models.deepseek_v41.model import DeepseekV41SWAAttention
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    tail_config = tail_binary_config()
    for owner in model.modules():
        if not isinstance(owner, DeepseekV41SWAAttention):
            continue
        # The attention owns the actual WO-B object. Traversal names and
        # checkpoint layer counts are irrelevant to its local projection.
        module = owner.wo_b
        eligible = (type(module.quant_method) is AscendUnquantizedLinearMethod and
                    accepts_weight(module.weight, bf16=torch.bfloat16,
                                   get_format=torch_npu.get_npu_format, full_row_tiles=True,
                                   variable_tiles=tail_config is not None))
        if eligible:
            preload(module.weight.device, tail_config)
        module._ttr_wob_target = eligible


def prepare(model):
    """Resolve the concrete module after all weight and wrapper transformations."""
    if CONTRACT_032:
        prepare_032(model)
        return

    for name, module in model.named_modules(remove_duplicate=False):
        if name not in TARGETS:
            continue
        weight = module.weight
        eligible = (module.tp_size == 4 and
                    type(module.quant_method).__name__ == 'AscendUnquantizedLinearMethod')
        module._ttr_wob_target = eligible
        if not eligible or weight.device.type != 'npu' or weight.dtype != torch.bfloat16:
            continue
        if (weight.shape != (5120, 2048) or weight.storage_offset() != 0 or
                not weight.is_contiguous() or torch_npu.get_npu_format(weight) != 29 or
                weight.untyped_storage().nbytes() != 5120 * 2048 * 2):
            continue
        preload(weight.device)


def run_candidate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    kernel = _kernels.get(x.device)
    tail_kernel = _tail_kernels.get(x.device)
    if tail_kernel is not None:
        if kernel is not None and accepts(
            x, weight, bf16=torch.bfloat16, get_format=torch_npu.get_npu_format, full_row_tiles=True,
        ):
            return kernel(x, weight)
        if accepts(x, weight, bf16=torch.bfloat16, get_format=torch_npu.get_npu_format, variable_tiles=True):
            return tail_kernel(x, weight)
        return None
    if kernel is None or not accepts(
        x, weight, bf16=torch.bfloat16, get_format=torch_npu.get_npu_format,
        full_row_tiles=CONTRACT_032, pad_tail=CONTRACT_032,
    ):
        return None
    rows = x.shape[0]
    tail = -rows % ROW_TILE
    if tail:
        # GEMM rows are independent. The native bias-free projection never
        # consumes the padded output rows, and all real rows keep their order.
        padded = torch.nn.functional.pad(x, (0, 0, 0, tail))
        return kernel(padded, weight).narrow(0, 0, rows)
    return kernel(x, weight)


def run(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # A single captured node handles both the wide and the residual short batches.
    result = run_candidate(x, weight)
    if result is not None:
        return result
    return torch.ops.vllm.unquantized_gemm(x, weight, None)


def fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(op_name='ttr_1017_wo_b_postload', op_func=run,
                          fake_impl=fake, mutates_args=[], dispatch_key='PrivateUse1')
