"""FP8 down projection for four or five rows of Qwen4 top-8 on TP2 Ada.

For one output tile, one CTA loads the matrix for all rows routed to
a particular expert. Both FP8 scales, the routing weight, and the final
conversion stay per assignment in the same order as the vLLM reference.
"""
import torch

from target_shapes import ROWS as _ROWS,SIZES,features
import triton
import triton.language as tl


@triton.jit
def _down(A,B,C,SA,SB,R,I,
          sam:tl.constexpr,sak:tl.constexpr,sbe:tl.constexpr,
          sbn:tl.constexpr,sbk:tl.constexpr,ASSIGN:tl.constexpr):
    p=tl.program_id(0)
    task=p//16
    stripe=p%16
    j=stripe*128+tl.arange(0,128)
    e=tl.load(I+task)
    if (e<0)|(e>=256):
        # The reference uses -1 for a non-local expert.
        tl.device_assert(e==-1,"invalid Qwen4 expert id")
        tl.store(C+task*2048+j,tl.full((128,),0.,tl.bfloat16))
        return
    m=tl.arange(0,16)
    if ASSIGN==32:
        a=tl.load(I+2*m)==e
        b=tl.load(I+2*m+1)==e
        dst=tl.where(a,2*m,tl.where(b,2*m+1,32))
        repeated=tl.max((a&b).to(tl.int32),axis=0)>0
    else:
        tl.static_assert(ASSIGN==40)
        # Ten four-element groups, each entirely within a top-8 row.
        r=4*m
        a=tl.load(I+r,m<10,-1)==e
        b=tl.load(I+r+1,m<10,-1)==e
        c=tl.load(I+r+2,m<10,-1)==e
        d=tl.load(I+r+3,m<10,-1)==e
        dst=tl.where(a,r,tl.where(b,r+1,tl.where(c,r+2,tl.where(d,r+3,40))))
        dup=(a&b)|(c&d)|((a|b)&(c|d))
        repeated=tl.max(dup.to(tl.int32),axis=0)>0
    # Out-of-contract duplicates get one writer per assignment.
    if (tl.min(dst,axis=0)!=task)&(repeated==0):
        return
    dst=tl.where(repeated,tl.where(m==0,task,ASSIGN),dst)
    mask=dst<ASSIGN
    src=tl.where(mask,dst,0)
    acc=tl.zeros([16,128],tl.float32)
    for k in range(2):
        ki=k*128+tl.arange(0,128)
        w=tl.load(B+e*2048*256+j[:,None]*256+ki[None,:])
        x=tl.load(A+src[:,None]*256+ki[None,:])
        ax=tl.load(SA+src*sam+k*sak)
        bx=tl.load(SB+e*sbe+stripe*sbn+k*sbk)
        acc+=tl.dot(x,tl.trans(w))*ax[:,None]*bx
    prob=tl.load(R+src)
    acc*=prob[:,None]
    tl.store(C+src[:,None]*2048+j[None,:],acc.to(tl.bfloat16),mask[:,None])


def eligible(a,b,c,sa,sb,prob,ids):
    m=c.shape[0] if c.ndim==3 else 0
    return (m in SIZES and a.shape==(m*8,256) and b.shape==(256,2048,256)
            and c.shape==(m,8,2048) and ids.shape==(m*8,) and prob.shape==(m,8)
            and sa is not None and sb is not None
            and sa.shape==(m*8,2) and sb.shape==(256,16,2)
            and ids.dtype in (torch.int32,torch.int64)
            and prob.dtype==sa.dtype==sb.dtype==torch.float32
            and c.dtype==torch.bfloat16 and a.dtype==b.dtype==torch.float8_e4m3fn
            and a.is_cuda and all(t.device==a.device for t in (b,c,sa,sb,ids,prob))
            and all(t.is_contiguous() for t in (a,b,c,ids,prob)))


_active=set()


def down(a,b,c,sa,sb,prob,ids):
    m=c.shape[0]
    if m not in _active:
        if torch.cuda.get_device_capability(a.device)!=(8,9):
            raise RuntimeError("expected SM89")
        print("Q4_ROUTED_READY",a.device.index,8*m,flush=True)
        _active.add(m)
    _down[(128*m,)](a,b,c,sa,sb,prob,ids,*sa.stride(),*sb.stride(),8*m,num_warps=4,num_stages=3)
