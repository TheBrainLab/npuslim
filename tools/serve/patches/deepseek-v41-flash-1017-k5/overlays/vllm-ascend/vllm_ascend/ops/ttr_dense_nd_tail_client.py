"""Uninstalled, opt-in 910C BF16 direct-store experiment, using the ACL binary API."""
import ctypes as ct
import hashlib
from pathlib import Path


class Arguments(ct.Structure):
    _fields_ = [('a', ct.c_void_p), ('b', ct.c_void_p), ('d', ct.c_void_p),
                ('m', ct.c_uint32), ('n', ct.c_uint32), ('k', ct.c_uint32)]


def validate_dimensions(m, n, k, *, wide_tile=False, block_k=128, variable_tiles=False):
    if block_k not in (128, 256) or (block_k == 256 and not wide_tile):
        raise ValueError('BK256 requires the wide tile')
    tiles = (128, 256, block_k) if wide_tile else (64, 128, block_k)
    if variable_tiles:
        if block_k != 256:
            raise ValueError('Variable tiles require the wide BK256 binary')
        # A and D are ND. B has no physical padding beyond its complete NZ fractals.
        tiles = (1, 16, 16)
    if any(not 0 < size <= 65535 or size % tile for size, tile in zip((m, n, k), tiles)):
        raise ValueError(f'Unsupported device dimensions {(m, n, k)}')


def checked(code, operation):
    if code:
        raise RuntimeError(f'{operation} returned ACL error {code}')


class DirectKernel:
    def __init__(self, binary, expected_sha256, device, *, wide_tile=False, block_k=128, variable_tiles=False):
        import torch
        import torch_npu
        self.torch, self.npu = torch, torch_npu
        self.device = torch.device(device)
        self.wide_tile = wide_tile
        self.block_k = block_k
        self.variable_tiles = variable_tiles
        if not variable_tiles:
            raise ValueError('This binary always uses physical tail dimensions')
        validate_dimensions(128, 256, 256, wide_tile=wide_tile, block_k=block_k,
                            variable_tiles=variable_tiles)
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
            entry = b'bf16_cube_direct_wide' if wide_tile else b'bf16_cube_direct'
            if block_k == 256:
                entry = b'bf16_cube_direct_wide_bk256'
            if variable_tiles:
                entry = b'bf16_cube_dense_nd_physical_tail'
            status = self.acl.aclrtBinaryGetFunction(self.module, entry, ct.byref(self.function))
            if status:
                self.close()
                checked(status, 'get function')

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __call__(self, a, weight_nd):
        torch, npu = self.torch, self.npu
        if not self.function or a.ndim != 2 or weight_nd.ndim != 2 or a.shape[1] != weight_nd.shape[1]:
            raise ValueError('Expected open kernel, A[M,K], and B[N,K]')
        m, k = a.shape
        n = weight_nd.shape[0]
        validate_dimensions(m, n, k, wide_tile=self.wide_tile, block_k=self.block_k,
                            variable_tiles=self.variable_tiles)
        for item in (a, weight_nd):
            if (item.device != self.device or item.dtype != torch.bfloat16 or item.storage_offset() != 0
                    or not item.is_contiguous()):
                raise ValueError('Expected same-device contiguous BF16 tensors at storage offset zero')
        if npu.get_npu_format(a) not in (0, 2) or npu.get_npu_format(weight_nd) not in (0, 2):
            raise ValueError('Expected original contiguous ND A and ND B')
        if weight_nd.untyped_storage().nbytes() != n * k * 2:
            raise ValueError("Expected exactly N*K BF16 ND backing elements")
        with torch.npu.device(self.device):
            result = torch.empty((m, n), device=self.device, dtype=torch.bfloat16)
            if npu.get_npu_format(result) not in (0, 2) or not result.is_contiguous():
                raise ValueError('Expected row-major ND destination')
            for tensor, elems in [(a, m*k), (weight_nd, n*k), (result, m*n)]:
                if tensor.untyped_storage().nbytes() < elems * 2:
                    raise ValueError('Backing storage too small')
            stream = torch.npu.current_stream(self.device)
            params = Arguments(a.data_ptr(), weight_nd.data_ptr(), result.data_ptr(), m, n, k)
            checked(self.acl.aclrtLaunchKernelWithHostArgs(self.function, 24, stream.npu_stream, None,
                                                          ct.byref(params), ct.sizeof(params), None, 0),
                    'launch')
            self.streams.add(stream.npu_stream)
            for tensor in a, weight_nd, result:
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
