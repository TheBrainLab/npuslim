"""Pinned standalone exact A3 QLI AIV sorter binary, no native QLI call."""
import ctypes as ct
import hashlib
from pathlib import Path

class Arguments(ct.Structure):
    _fields_=[(x,ct.c_void_p) for x in ('score','metadata','offsets','seq','valid','out')]+[
        (x,ct.c_uint32) for x in ('rows','bound','row_start','topk')]

class DirectSort:
    ENTRY=b'qli_native_priority_sort_a3'
    def __init__(self,binary,expected_sha256,device):
        import torch,torch_npu
        self.torch=torch;self.npu=torch_npu;self.device=torch.device(device)
        if self.device.type!='npu' or self.device.index is None:raise ValueError('Select concrete NPU')
        p=Path(binary);r=hashlib.sha256(p.read_bytes()).hexdigest()
        if r!=expected_sha256:raise ValueError('Unpinned AIV ELF')
        if ct.sizeof(Arguments)!=64 or Arguments.rows.offset!=48:raise ValueError('Unexpected kernel ABI')
        self.acl=ct.CDLL('libascendcl.so');self.module=ct.c_void_p();self.function=ct.c_void_p();self.streams=set()
        ptr=ct.c_void_p
        sig={'aclrtBinaryLoadFromFile':[ct.c_char_p,ptr,ct.POINTER(ptr)],
             'aclrtBinaryGetFunction':[ptr,ct.c_char_p,ct.POINTER(ptr)],
             'aclrtLaunchKernelWithHostArgs':[ptr,ct.c_uint32,ptr,ptr,ptr,ct.c_size_t,ptr,ct.c_size_t],
             'aclrtSynchronizeStream':[ptr],'aclrtBinaryUnLoad':[ptr]}
        for name,args in sig.items():
            f=getattr(self.acl,name);f.argtypes=args;f.restype=ct.c_int
        with torch.npu.device(self.device):
            torch.npu.current_stream(self.device)
            self.call('aclrtBinaryLoadFromFile',bytes(p.resolve()),None,ct.byref(self.module))
            self.call('aclrtBinaryGetFunction',self.module,self.ENTRY,ct.byref(self.function))

    def call(self,name,*args):
        x=getattr(self.acl,name)(*args)
        if x:raise RuntimeError(f'{name} failed: {x}')

    def __call__(self,score,metadata,offsets,seq,valid,topk,row_start=0):
        torch=self.torch;npu=self.npu
        if score.ndim!=2 or score.dtype!=torch.float32:raise ValueError('Score must be untouched contiguous ND FP32')
        rows,bound=score.shape
        if rows<=0 or bound<=0 or bound>=2**31 or not 0<topk<=2048 or row_start<0:
            raise ValueError('Native sparse-count and logical geometry differs')
        if seq.ndim!=1 or valid.ndim!=1 or seq.shape!=valid.shape or row_start+rows>seq.numel():
            raise ValueError('Wrong live native row descriptors')
        if metadata.dtype!=torch.int32 or metadata.numel()!=1024 or offsets.ndim!=1 or offsets.numel()<2:
            raise ValueError('Wrong native A3 metadata protocol')
        for x in (metadata,offsets,seq,valid):
            if x.dtype!=torch.int32:raise ValueError('Expected int32 metadata')
        with torch.npu.device(self.device):
            out=torch.empty((rows,topk),dtype=torch.int32,device=self.device)
            items=(score,metadata,offsets,seq,valid,out)
            for x in items:
                if x.device!=self.device or not x.is_contiguous() or npu.get_npu_format(x) not in (0,2):
                    raise ValueError('Expected same-device contiguous ND, no layout conversion')
            # Preserve arbitrary native sparse_count; one AIV if row borders
            # are not block aligned avoids crossed DMA row writes.
            blocknum=min(rows,48) if topk%8==0 else 1
            stream=torch.npu.current_stream(self.device);args=Arguments(*[x.data_ptr() for x in items],rows,bound,row_start,topk)
            self.call('aclrtLaunchKernelWithHostArgs',self.function,blocknum,stream.npu_stream,None,
                      ct.byref(args),ct.sizeof(args),None,0)
            self.streams.add(stream.npu_stream)
            for x in items:x.record_stream(stream)
        return out

    def close(self):
        if self.module:
            with self.torch.npu.device(self.device):
                for s in self.streams:self.call('aclrtSynchronizeStream',s)
                self.call('aclrtBinaryUnLoad',self.module)
                self.module=ct.c_void_p();self.function=ct.c_void_p();self.streams.clear()
