"""Write complete causal mode1 blocks at the native shared-buffer address."""
import triton
import triton.language as tl


@triton.jit
def _source_blocks(Qstart,Used,Pos,Output,REQUESTS:tl.constexpr,
                   STEPS:tl.constexpr,SLOTS:tl.constexpr,WIDTH:tl.constexpr,COLS:tl.constexpr):
    row=tl.program_id(0)
    lo=tl.full((1,),0,tl.int32)
    hi=tl.full((1,),REQUESTS,tl.int32)
    for _ in tl.static_range(STEPS):
        mid=(lo+hi)//2
        end=tl.load(Qstart+mid+1,mid<REQUESTS,0)
        right=(mid<REQUESTS)&(row>=end)
        lo=tl.where(right,mid+1,lo)
        hi=tl.where(right,hi,mid)
    active=lo<REQUESTS
    end=tl.load(Qstart+lo+1,active,0)
    used=tl.load(Used+lo,active,0)
    p=tl.load(Pos+row).to(tl.int32)
    n=tl.where(active,tl.maximum(0,tl.minimum(used,tl.minimum(used-(end-row-1),p+1))),0)
    col=tl.arange(0,COLS)
    block=tl.where(col*WIDTH<n,col,-1)
    tl.store(Output+row*SLOTS+col,block,col<SLOTS)


def write_blocks(offsets,lengths,positions,blocks,slots,width):
    rows=positions.numel()
    requests=lengths.numel()
    _source_blocks[(rows,)](offsets,lengths,positions,blocks,requests,
                          requests.bit_length()+1,slots,width,triton.next_power_of_2(slots),num_stages=1)
    return blocks
