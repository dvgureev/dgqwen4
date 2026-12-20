"""Experimental projection groups for the TP2 shared expert and router."""
import torch
import triton
import triton.language as tl
from small_hc import _proj,_finish
from target_shapes import ROWS as _ROWS,SIZES,features


def tables(device):
    x=torch.arange(-32768,32768,device=device,dtype=torch.int32).short().view(torch.bfloat16)
    sigmoid=torch.sigmoid(x)
    silu=torch.empty_like(x)
    torch.ops._C.silu_and_mul(silu.view(-1,256),
        torch.cat((x.view(-1,256),torch.ones_like(x).view(-1,256)),1))
    return sigmoid,silu


@triton.jit
def _sum8(X,idx,S:tl.constexpr):
    v=tl.load(X+idx).to(tl.float32)
    for i in tl.static_range(1,8):
        y=tl.load(X+i*S+idx).to(tl.float32)
        v=tl.inline_asm_elementwise("add.rn.f32 $0,$1,$2;",constraints="=f,f,f",
                                    args=[v,y],dtype=tl.float32,is_pure=True,pack=1)
    return v.to(tl.bfloat16)


@triton.jit
def _act(G,O,T,M:tl.constexpr,B:tl.constexpr):
    ids=tl.program_id(0)*B+tl.arange(0,B)
    src=ids+(ids//256)*256
    v=_sum8(G,src,M*512)
    u=_sum8(G,src+256,M*512)
    ix=v.to(tl.int16,bitcast=True).to(tl.int32)+32768
    y=tl.load(T+ix)
    tl.store(O+ids,y.to(tl.float32)*u.to(tl.float32))


@triton.jit
def _down(X,W,G,S,O,M:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    n=tl.program_id(0)
    m=tl.arange(0,16)
    j=n*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    v=tl.load(G+m,m<M,0.)
    ix=v.to(tl.int16,bitcast=True).to(tl.int32)+32768
    gate=tl.load(S+ix).to(tl.float32)
    acc=tl.zeros([16,BN],tl.float32)
    for step in range(256//BK):
        a=tl.load(X+m[:,None]*256+step*BK+k[None,:],m[:,None]<M,0.)
        b=tl.load(W+j[:,None]*256+step*BK+k[None,:])
        acc=tl.dot(a,tl.trans(b),acc)
    y=acc.to(tl.bfloat16).to(tl.float32)*gate[:,None]
    tl.store(O+m[:,None]*2048+j[None,:],y,m[:,None]<M)


def up(x,w,table,cfg=(16,128,1,1)):
    bn,bk,nw,st=cfg
    m=x.shape[0]
    assert m in (4,5)
    partial=x.new_empty((8,m,512))
    _proj[(8*(512//bn),)](x,w,partial,m,512,2048,8,bn,bk,False,num_warps=nw,num_stages=st)
    out=x.new_empty((m,256))
    _act[(8*m,)](partial,out,table,m,32,num_warps=1)
    return out


def router(x,w,cfg=(16,128,1,1)):
    bn,bk,nw,st=cfg
    m=x.shape[0]
    assert m in (4,5)
    partial=x.new_empty((8,m,256))
    _proj[(8*(256//bn),)](x,w,partial,m,256,2048,8,bn,bk,False,num_warps=nw,num_stages=st)
    out=x.new_empty((m,256))
    _finish[(8*m,)](partial,out,m,256,8,32,False,num_warps=1)
    return out


def down(x,w,g,table,cfg=(8,128,1,2)):
    bn,bk,nw,st=cfg
    m=x.shape[0]
    assert m in (4,5)
    out=x.new_empty((m,2048))
    _down[(2048//bn,)](x,w,g,table,out,m,bn,bk,num_warps=nw,num_stages=st)
    return out

_layers=set()
_tables=None


def apply(x,layer,table,columns=False):
    sigm,silu=table
    if columns:
        from columns import selected
        v=selected(x,layer.gate_up_proj.weight,silu,2)
    else:
        v=up(x,layer.gate_up_proj.weight,silu,(8,64,1,1))
    g=layer.expert_gate(x)[0]
    return v,down(v,layer.down_proj.weight,g,sigm,(32,128,2,2))


@torch.inference_mode()
def initialize():
    device=torch.device("cuda",torch.cuda.current_device())
    return tables(device)


def register(block,index,audit,columns=False):
    global _tables
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,RowParallelLinear,UnquantizedLinearMethod)
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
    from vllm import envs
    layer=block.shared_expert
    if (torch.cuda.get_device_capability()!=(8,9) or type(layer) is not Qwen3MoeMLP
            or block.replicate_shared_expert or block.is_sequence_parallel
            or index not in range(40) or index in _layers or envs.VLLM_BATCH_INVARIANT
            or type(layer.act_fn).__name__!="SiluAndMul" or layer.expert_gate is None):
        raise RuntimeError("unrecognized shared expert")
    a,b=layer.gate_up_proj,layer.down_proj
    if (type(a) is not MergedColumnParallelLinear or type(b) is not RowParallelLinear
            or not b.input_is_parallel or b.reduce_results or a.tp_size!=2 or b.tp_size!=2
            or a.weight.shape!=(512,2048) or b.weight.shape!=(2048,256)
            or layer.expert_gate.weight.shape!=(1,2048)
            or any(t.bias is not None or not t.weight.is_contiguous()
                   or t.weight.dtype!=torch.bfloat16 or type(t.quant_method) is not UnquantizedLinearMethod
                   for t in (a,b,layer.expert_gate))):
        raise RuntimeError("unrecognized shared matrices")
    if _tables is None:
        _tables=initialize()
    if columns:
        from columns import register as install_columns
        install_columns(block,index,audit,_tables[1])
    native=layer.forward

    def project(x):
        if not (features(x) and x.dtype==torch.bfloat16 and x.is_contiguous()):
            return native(x)
        v,y=apply(x,layer,_tables,columns)
        if audit:
            from audit_shared import checked
            ref_v=layer.act_fn(a(x)[0])
            return checked(native(x),y,ref_v,v,index)
        return y

    layer.forward=project
    _layers.add(index)
    if len(_layers)==40:
        print("Q4_SHARED_READY",torch.cuda.current_device(),40,flush=True)
