"""Prepare the previously qualified immutable WO-A NK cache before tracing."""
import os
import torch


def prepare(model, *, enabled=None, get_format=None):
    if enabled is None:
        enabled = os.environ.get('R7_NATIVE_WO_A_TRANSPOSE', '0') == '1'
    result = dict(enabled=enabled, count=0, new=0, shadow_bytes=0,
                  allocated_copy_bytes=0, aliases=0)
    if not enabled:
        return result
    if get_format is None:
        import torch_npu
        get_format = torch_npu.get_npu_format
    with torch.inference_mode():
        for name, layer in model.named_modules():
            if not (name == 'wo_a' or name.endswith('.wo_a')):
                continue
            weight = getattr(layer, 'weight', None)
            if (weight is None or weight.dtype != torch.bfloat16
                    or tuple(weight.shape) != (1, 4096, 1024)
                    or get_format(weight) not in (0, 2)):
                continue
            if not hasattr(layer, '_r7_wo_a_nk'):
                layer._r7_wo_a_nk = weight[0].t().contiguous()
                result['new'] += 1
            cached = layer._r7_wo_a_nk
            assert cached.shape == (1024, 4096) and cached.is_contiguous()
            assert cached.dtype == weight.dtype and cached.device == weight.device
            result['count'] += 1
            result['shadow_bytes'] += cached.numel()*cached.element_size()
            if cached.data_ptr() == weight.data_ptr():
                result['aliases'] += 1
            else:
                result['allocated_copy_bytes'] += cached.numel()*cached.element_size()
    return result
