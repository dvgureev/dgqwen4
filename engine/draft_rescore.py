"""Use packed scores to choose rows and recompute those rows with the FP8 proposal."""
import torch
import triton
import triton.language as tl
from draft_i4 import project
from draft_order import VOCAB


@triton.jit
def _pick(A,I,LENGTH:tl.constexpr,TILE:tl.constexpr,NR:tl.constexpr):
    # Interleave the tiles to avoid collapsing adjacent byte tokens.
    r=tl.program_id(0)*NR+tl.arange(0,NR)
    c=tl.arange(0,TILE)
    j=tl.load(A+c[:,None]*LENGTH+r[None,:],r[None,:]<LENGTH,-float("inf"))
    _,p=tl.max(j.to(tl.float32),axis=0,return_indices=True,return_indices_tie_break_left=True)
    tl.store(I+r,p,mask=r<LENGTH)


@triton.jit
def _recompute(X,W,S,I,O,LENGTH:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    p=tl.load(I+row,row<LENGTH,0)
    idx=row+p*LENGTH
    k=tl.arange(0,2048)
    f=tl.load(S+idx,row<LENGTH,0.).to(tl.float32)
    a=tl.load(X+k).to(tl.float32)
    w=tl.load(W+idx[:,None]*2048+k[None,:],row[:,None]<LENGTH,0.)
    score=tl.sum(w.to(tl.float32)*a[None,:],1)*f
    value=score.to(tl.bfloat16).to(tl.float32)
    tl.store(O+row,value.to(tl.int32,bitcast=True)|p,row<LENGTH)


@triton.jit
def _restore(A,V,Y,WIDTH:tl.constexpr,LENGTH:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    t=tl.program_id(0)*B+tl.arange(0,B)
    idx=tl.load(V+t,t<N,-1)
    col=idx%WIDTH
    word=tl.load(A+(idx//WIDTH)*LENGTH+col%LENGTH,idx>=0,0)
    mask=(idx>=0)&((word&65535)==(col//LENGTH))
    score=(word&-65536).to(tl.float32,bitcast=True)
    tl.store(Y+t,tl.where(mask,score,-float("inf")),t<N)


def compact(x,w,scales,integer,tile=64,group=1,warps=4):
    assert integer.n%tile==0 and w.shape==(integer.n,2048) and w.is_contiguous()
    assert scales.numel()==integer.n and scales.is_contiguous()
    assert x.device==w.device==scales.device and x.dtype==torch.bfloat16
    n=integer.n//tile
    z=project(x,integer)
    pos=x.new_empty((n,),dtype=torch.int32)
    words=torch.empty_like(pos)
    _pick[(triton.cdiv(n,64),)](z,pos,n,tile,64,num_warps=4)
    _recompute[(triton.cdiv(n,group),)](x,w,scales,pos,words,n,group,num_warps=warps)
    return words.view(1,-1)


def restore(data,mapping,width,tile=64):
    assert data.shape==(1,2*width//tile) and data.is_contiguous() and data.dtype==torch.int32
    assert mapping.shape==(VOCAB,) and mapping.is_contiguous()
    assert data.device==mapping.device and mapping.dtype==torch.int32
    out=data.new_empty((1,VOCAB),dtype=torch.bfloat16)
    _restore[(triton.cdiv(VOCAB,1024),)](data,mapping,out,width,width//tile,VOCAB,1024)
    return out


@torch.inference_mode()
def prepare_sparse(short,rank,tile):
    from draft_i4 import pack
    w=short.weight.t()
    if (tile not in (32,64,128) or short.width not in (75776,61440)
            or torch.cuda.get_device_capability(w.device)!=(8,9) or w.dtype!=torch.float8_e4m3fn
            or w.shape!=(short.width,2048) or torch.cuda.is_current_stream_capturing()):
        raise RuntimeError("expected FP8 proposals on Ada")
    short.integer=pack(w,short.weight_scale)
    short.tile=tile
    for i in range(2):
        x=torch.arange(2048,dtype=torch.float32,device=w.device)
        x=((x*(i+1)*.03125).sin()*.1).view(1,2048).bfloat16()
        words=compact(x,w,short.weight_scale,short.integer,tile)
        count=short.width//tile
        pos=project(x,short.integer).view(tile,-1).argmax(0)
        rows=pos*count+torch.arange(count,device=w.device)
        selected=w.view(torch.uint8).index_select(0,rows).view(w.dtype)
        reference=(selected.float()*x.float()).sum(1)*short.weight_scale.reshape(-1)[rows]
        score=(words[0]&-65536).view(torch.float32)
        if (not torch.equal(pos,(words[0]&65535).long()) or not torch.isfinite(score).all()
                or not torch.allclose(score,reference,atol=.00002,rtol=.0041)):
            raise ArithmeticError("MTP shortlist recomputation mismatch")
    print("Q4_SPARSE_READY",rank,short.width,tile,flush=True)
