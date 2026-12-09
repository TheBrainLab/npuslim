"""Uninstalled, opt-in 910C BF16 direct-store experiment, using the ACL binary API."""
import ctypes as ct
import hashlib
from pathlib import Path


class Arguments(ct.Structure):
    _fields_ = [('a', ct.c_void_p), ('b', ct.c_void_p), ('d', ct.c_void_p),
                ('m', ct.c_uint32), ('n', ct.c_uint32), ('k', ct.c_uint32)]


def validate_dimensions(m, n, k, *, wide_tile=False, block_k=128):
    if block_k not in (128, 256) or (block_k == 256 and not wide_tile):
        raise ValueError('BK256 requires the wide tile')
    tiles = (128, 16, 256)
    if not wide_tile or block_k != 256:
        raise ValueError('Expected 128x256x256 ND kernel')
    if any(not 0 < size <= 65535 or size % tile for size, tile in zip((m, n, k), tiles)):
        raise ValueError(f'Unsupported full-tile dimensions {(m, n, k)}')


def checked(code, operation):
    if code:
        raise RuntimeError(f'{operation} returned ACL error {code}')


class DirectKernel:
    def __init__(self, binary, expected_sha256, device, *, wide_tile=False, block_k=128):
        import torch
        import torch_npu
        self.torch, self.npu = torch, torch_npu
        self.device = torch.device(device)
        self.wide_tile = wide_tile
        self.block_k = block_k
        validate_dimensions(128, 256, 256, wide_tile=wide_tile, block_k=block_k)
        if self.device.type != 'npu' or self.device.index is None:
            raise ValueError('Select a concrete NPU device')
        path = Path(binary)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('Device binary checksum differs from its build manifest')
        if ct.sizeof(Arguments) != 40 or Arguments.m.offset != 24:
            raise ValueError('Unexpected host argument ABI')
        self.acl = ct.CDLL('libascendcl.so')
        self.module, self.function = ct.c_void_p(), ct.c_void_p()
        self.streams = set()
        signatures = {
            'aclrtBinaryLoadFromFile': [ct.c_char_p, ct.c_void_p, ct.POINTER(ct.c_void_p)],
            'aclrtBinaryGetFunction': [ct.c_void_p, ct.c_char_p, ct.POINTER(ct.c_void_p)],
            'aclrtLaunchKernelWithHostArgs': [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_void_p,
                                              ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t],
            'aclrtSynchronizeStream': [ct.c_void_p],
            'aclrtBinaryUnLoad': [ct.c_void_p],
        }
        for name, signature in signatures.items():
            fn = getattr(self.acl, name)
            fn.argtypes, fn.restype = signature, ct.c_int
        with torch.npu.device(self.device):
            torch.npu.current_stream(self.device)
            checked(self.acl.aclrtBinaryLoadFromFile(bytes(path.resolve()), None, ct.byref(self.module)), 'load')
            entry = b'bf16_cube_nd_weight_tail'
            status = self.acl.aclrtBinaryGetFunction(self.module, entry, ct.byref(self.function))
            if status:
                self.close()
                checked(status, 'get function')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __call__(self, a, weight):
        torch, npu = self.torch, self.npu
        if not self.function or a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1]:
            raise ValueError('Expected open kernel, A[M,K], and B[N,K]')
        m, k = a.shape
        n = weight.shape[0]
        validate_dimensions(m, n, k, wide_tile=self.wide_tile, block_k=self.block_k)
        for item in (a, weight):
            if (item.device != self.device or item.dtype != torch.bfloat16 or item.storage_offset() != 0
                    or not item.is_contiguous()):
                raise ValueError('Expected same-device contiguous BF16 tensors at storage offset zero')
        if npu.get_npu_format(a) not in (0, 2) or npu.get_npu_format(weight) not in (0, 2):
            raise ValueError('Expected contiguous row-major ND A and ND B')
        if weight.untyped_storage().nbytes() != n * k * 2:
            raise ValueError("Expected exactly N x K BF16 weight elements")
        with torch.npu.device(self.device):
            result = torch.empty((m, n), device=self.device, dtype=torch.bfloat16)
            if npu.get_npu_format(result) not in (0, 2) or not result.is_contiguous():
                raise ValueError('Expected row-major ND destination')
            for tensor, elems in [(a, m*k), (weight, n*k), (result, m*n)]:
                if tensor.untyped_storage().nbytes() < elems * 2:
                    raise ValueError('Backing storage too small')
            stream = torch.npu.current_stream(self.device)
            params = Arguments(a.data_ptr(), weight.data_ptr(), result.data_ptr(), m, n, k)
            checked(self.acl.aclrtLaunchKernelWithHostArgs(self.function, 24, stream.npu_stream, None,
                                                          ct.byref(params), ct.sizeof(params), None, 0),
                    'launch')
            self.streams.add(stream.npu_stream)
            for tensor in a, weight, result:
                tensor.record_stream(stream)
        return result

    def close(self):
        if self.module:
            with self.torch.npu.device(self.device):
                for stream in self.streams:
                    checked(self.acl.aclrtSynchronizeStream(stream), 'drain')
                checked(self.acl.aclrtBinaryUnLoad(self.module), 'unload')
                self.function, self.module = ct.c_void_p(), ct.c_void_p()
                self.streams.clear()
