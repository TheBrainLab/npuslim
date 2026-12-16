"""Private finite-component loader; no model/runtime hooks or processes."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import struct

import torch
from compare_deepseek_gmm2_control_elf import sections

_kernels={}
_rows={}


def _check(code,label):
    if code!=0:raise RuntimeError(label+': '+str(code))


class NativeKernel:
    def __init__(self,path,expected_sha256):
        raw=Path(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==expected_sha256
        elf=sections(raw)
        assert elf['__CCE_KernelArgSize']['sha256']==hashlib.sha256(struct.pack('<I',64)).hexdigest()
        assert elf['.ascend.meta.p']['sha256']==hashlib.sha256(struct.pack('<HHI',1,4,3)).hexdigest()
        self.lib=C.CDLL('libascendcl.so')
        for name,args in {
            'aclrtBinaryLoadFromFile':[C.c_char_p,C.c_void_p,C.POINTER(C.c_void_p)],
            'aclrtBinaryGetFunction':[C.c_void_p,C.c_char_p,C.POINTER(C.c_void_p)],
            'aclrtLaunchKernelWithHostArgs':[C.c_void_p,C.c_uint32,C.c_void_p,C.c_void_p,
                                            C.c_void_p,C.c_size_t,C.c_void_p,C.c_size_t],
        }.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=C.c_int
        self.binary,self.function=C.c_void_p(),C.c_void_p()
        _check(self.lib.aclrtBinaryLoadFromFile(os.fsencode(path),None,C.byref(self.binary)),'binary_load')
        _check(self.lib.aclrtBinaryGetFunction(self.binary,b'p',C.byref(self.function)),'function_lookup')

    def launch(self,x,gamma,y,q,scale,y32,rows):
        assert x.shape==(rows,5120) and y.shape==q.shape==y32.shape==x.shape
        assert gamma.shape==(5120,) and scale.shape==(rows,)
        assert x.dtype==gamma.dtype==y.dtype==torch.bfloat16
        assert q.dtype==torch.int8 and scale.dtype==y32.dtype==torch.float32
        tensors=x,gamma,y,q,scale,y32,_rows[rows]
        assert all(t.device==x.device and t.is_contiguous()and t.data_ptr()%32==0 for t in tensors)
        args=(C.c_void_p*8)(*(t.data_ptr()for t in tensors),None)
        stream=C.c_void_p(torch.npu.current_stream().npu_stream)
        _check(self.lib.aclrtLaunchKernelWithHostArgs(self.function,rows,stream,None,
            C.cast(args,C.c_void_p),C.sizeof(args),None,0),'launch')


def configure(records):
    assert not _kernels and not _rows and not torch.npu.is_current_stream_capturing()
    assert set(records)=={'bf16','cast'}
    for name,with_fp32 in [('bf16',False),('cast',True)]:
        record=records[name]
        _kernels[with_fp32]=NativeKernel(record['path'],record['sha256'])
    for rows in (1,5,6):_rows[rows]=torch.tensor([rows],dtype=torch.int64,device='npu')


def _invoke(x,gamma,with_fp32,outputs):
    assert type(with_fp32)is bool and x.shape[0]in(1,5,6)
    y,q,scale,y32=outputs
    _kernels[with_fp32].launch(x,gamma,y,q,scale,y32,x.shape[0])
    # For the BF16-only contract y32 is an unwritten temporary; its allocation
    # remains included in the candidate and is not an advertised fourth output.
    return y,q,scale,y32 if with_fp32 else torch.empty((0,),dtype=torch.float32,device=x.device)


def fused(x,gamma,with_fp32=False):
    y=torch.empty_like(x)
    q=torch.empty_like(x,dtype=torch.int8)
    scale=torch.empty((x.shape[0],),dtype=torch.float32,device=x.device)
    y32=torch.empty_like(x,dtype=torch.float32)
    return _invoke(x,gamma,with_fp32,(y,q,scale,y32))


def guarded_fused(x,gamma,with_fp32=False):
    assert not torch.npu.is_current_stream_capturing()
    records=[];outputs=[]
    for shape,dtype,sentinel in [(tuple(x.shape),torch.bfloat16,-3.125),
            (tuple(x.shape),torch.int8,91),((x.shape[0],),torch.float32,-17.75),
            (tuple(x.shape),torch.float32,-9.5)]:
        count=1
        for v in shape:count*=v
        guard=32//torch.empty((),dtype=dtype).element_size()
        storage=torch.full((count+2*guard,),sentinel,dtype=dtype,device=x.device)
        outputs.append(storage[guard:guard+count].view(shape))
        records.append((storage,guard,count,sentinel))
    out=_invoke(x,gamma,with_fp32,outputs)
    def verify():
        for i,(storage,guard,count,sentinel)in enumerate(records):
            cpu=storage.cpu()
            assert (cpu[:guard]==sentinel).all()and(cpu[guard+count:]==sentinel).all(),('output_canary',i)
            if i==3 and not with_fp32:assert (cpu==sentinel).all(),'Unused FP32 buffer was written'
        assert _rows[x.shape[0]].item()==x.shape[0],'Read-only row count changed'
        return len(records)
    return out,verify
