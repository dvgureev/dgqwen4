"""MTP-only candidate projection, integer blocks of 64. No target model code."""
from types import SimpleNamespace
import torch
import triton
import triton.language as tl


@torch.inference_mode()
def pack(w,scales,ratio=.92):
    # The source matrix belongs to an already separate FP8 proposal.
    assert w.ndim==2 and w.shape[1]==2048 and w.dtype==torch.float8_e4m3fn
    assert w.is_cuda and scales.device==w.device and w.stride(1)==1
    n=w.shape[0]
    assert scales.numel()==n and n%64==0 and .75<=ratio<=1.
    raw=torch.empty((n,8,32),device=w.device,dtype=torch.int32)
    mul=torch.empty((n,32),device=w.device,dtype=torch.float16)
    for i in range(0,n,2048):
        s=slice(i,i+2048)
        f=w[s].float().view(-1,32,64)
        unit=f.abs().amax(-1,keepdim=True).clamp_min_(1.e-9)*(ratio/7)
        q=(f/unit).round().clamp_(-8,7)
        # Least-squares correction of the step per independent block.
        c=(q*f).sum(-1)/q.square().sum(-1).clamp_min_(1.)
        mul[s]=c*scales[s].reshape(-1,1)
        b=(q+8).byte().reshape(-1,32,8,2,4)
        blob=(b[:,:,:,0] | (b[:,:,:,1]<<4)).contiguous().view(torch.int32)
        raw[s]=blob.squeeze(-1).transpose(1,2)
    if not bool(torch.isfinite(mul).all()):
        raise RuntimeError("unrepresentable draft scales")
    return SimpleNamespace(raw=raw,mul=mul,n=n)


@triton.jit
def _activate(X,Q,S,B):
    g=tl.program_id(0)
    i=g*64+tl.arange(0,64)
    x=tl.load(X+i).to(tl.float32)
    scale=tl.maximum(tl.max(tl.abs(x),0),1.e-20)*(1./127.)
    q=tl.extra.cuda.libdevice.float2int_rn(x/scale)
    q=tl.maximum(-127,tl.minimum(q,127))
    tl.store(S+g,scale)
    tl.store(B+g,-8*tl.sum(q,0))
    j=tl.arange(0,16)
    val=tl.reshape(q&255,(16,4))
    bits=tl.sum(val<<(tl.arange(0,4)[None,:]*8),1)
    tl.store(Q+32*j+g,bits)


@triton.jit
def _dot(a,b,c):
    return tl.inline_asm_elementwise("dp4a.s32.s32 $0,$1,$2,$3;",
                      constraints="=r,r,r,r",args=[a,b,c],
                      dtype=tl.int32, is_pure=True,pack=1)


@triton.jit
def _multiply(X,S,B,W,F,Y,R:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    g=tl.arange(0,32)
    # One lane per block of 64. The low and high nibbles are separate
    # packed vectors of four positive bytes. B removes the offset of 8.
    bias=tl.load(B+g)
    acc=tl.broadcast_to(bias[None,:],(R,32))
    for j in tl.static_range(8):
        x=tl.load(X+64*j+g)
        y=tl.load(X+64*j+32+g)
        v=tl.load(W+rows[:,None]*256+32*j+g[None,:])
        acc=_dot(x[None,:]+tl.zeros((R,32),tl.int32),v&0x0f0f0f0f,acc)
        acc=_dot(y[None,:]+tl.zeros((R,32),tl.int32),(v>>4)&0x0f0f0f0f,acc)
    k=tl.load(F+rows[:,None]*32+g[None,:]).to(tl.float32)
    scale=tl.load(S+g)
    out=tl.sum(acc.to(tl.float32)*(k*scale[None,:]),1)
    tl.store(Y+rows,out)


def project(x,pack,rows=8,warps=4):
    assert x.shape==(1,2048) and x.dtype==torch.bfloat16 and x.is_contiguous()
    assert x.is_cuda and x.device==pack.raw.device and pack.n%rows==0
    q=x.new_empty((16,32),dtype=torch.int32)
    s=x.new_empty((32,),dtype=torch.float32)
    b=x.new_empty((32,),dtype=torch.int32)
    y=x.new_empty((1,pack.n))
    _activate[(32,)](x,q,s,b,num_warps=1)
    _multiply[(pack.n//rows,)](q,s,b,pack.raw,pack.mul,y,rows,num_warps=warps)
    return y
