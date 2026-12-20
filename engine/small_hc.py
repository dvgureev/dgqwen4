"""SM89 HC projections for 3–5 rows. Preserve both BF16 boundaries and K order."""
import torch
import triton
import triton.language as tl
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu,_hc_up_gate_mix_triton_kernel

@triton.jit
def _proj(X,W,Y,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
          SPLIT:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SWAP:tl.constexpr):
    p=tl.program_id(0)
    if SWAP:
        split=p//(N//BN)
        n=p%(N//BN)
    else:
        split=p%SPLIT
        n=p//SPLIT
    m=tl.arange(0,16)
    j=n*BN+tl.arange(0,BN)
    i=split*(K//SPLIT)+tl.arange(0,BK)
    acc=tl.zeros([16,BN],tl.float32)
    for k in range(0,(K//SPLIT)//BK):
        a=tl.load(X+m[:,None]*K+k*BK+i[None,:],m[:,None]<M,0.)
        b=tl.load(W+j[:,None]*K+k*BK+i[None,:])
        acc=tl.dot(a,tl.trans(b),acc)
    tl.store(Y+split*M*N+m[:,None]*N+j[None,:],acc,m[:,None]<M)


@triton.jit
def _finish(Y,D,M:tl.constexpr,N:tl.constexpr,SPLIT:tl.constexpr,
            BLOCK:tl.constexpr,HC:tl.constexpr):
    idx=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    acc=tl.load(Y+idx,idx<M*N,0.).to(tl.float32)
    for i in tl.static_range(1,SPLIT):
        part=tl.load(Y+i*M*N+idx,idx<M*N,0.).to(tl.float32)
        acc=tl.inline_asm_elementwise("add.rn.f32 $0,$1,$2;",constraints="=f,f,f",
                                      args=[acc,part],dtype=tl.float32,is_pure=True,pack=1)
    v=acc.to(tl.bfloat16)
    if HC:
        x=v.to(tl.float32)*.25
        v=tl.where(idx%N<256,(x*tl.sigmoid(x)).to(tl.bfloat16),v)
    tl.store(D+idx,v,idx<M*N)


def down(x,w):
    m=x.shape[0]
    partial=x.new_empty((16,m,272))
    _proj[(272,)](x,w,partial,m,272,8192,16,16,128,False,num_warps=2,num_stages=2)
    full=x.new_empty((m,272))
    _finish[(triton.cdiv(272*m,32),)](partial,full,m,272,16,32,True,num_warps=1)
    return full[:,:256],full[:,256:260]


def up(x,h,w):
    m=x.shape[0]
    y=h.new_empty((m,2048))
    _hc_up_gate_mix_triton_kernel[(256,)](x,w,h,y,m,*x.stride(),*w.stride(),*h.stride(),
                        2048,256,4,16,32,64,num_warps=2,num_stages=1)
    return y


def reference(x,w):
    dense=torch.nn.functional.linear(x,w)
    return hc_silu(dense[:,:256],4),dense[:,256:260]


def identical(a,b):
    if a.shape!=b.shape or a.dtype!=torch.bfloat16 or a.dtype!=b.dtype:
        return False
    return torch.equal(a.view(torch.int16),b.view(torch.int16))


_initialized=False


@torch.inference_mode()
def initialize():
    global _initialized
    if _initialized:
        return
    from ada_hc import mix
    dev=torch.device("cuda",torch.cuda.current_device())
    if torch.cuda.get_device_capability(dev)!=(8,9) or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SM89 projection check requires eager startup")
    rng=torch.Generator(device=dev).manual_seed(765219)
    def rand(*shape):
        return torch.randn(*shape,dtype=torch.bfloat16,device=dev,generator=rng)
    w=rand(272,8192)*.015625
    gate=rand(8192,256)*.0625
    for m in (1,3,4,5):
        h=rand(m,8192)
        x=rand(m,256)
        if m>1:
            val,extra=down(h,w)
            orig,inj=reference(h,w)
            if not (identical(val,orig) and identical(extra,inj)):
                raise RuntimeError("SM89 projection startup mismatch")
            x=val
        if not identical(up(x,h,gate),mix(x.contiguous(),h,gate)):
            raise RuntimeError("SM89 gate startup mismatch")
    _initialized=True
    print("Q4_SMALL_READY",dev.index,4,flush=True)
