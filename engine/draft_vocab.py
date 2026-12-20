"""Shorter Q projection on the private FP8 copy. P and the acceptance kernels are unchanged."""
import copy
from types import SimpleNamespace
import torch
from vllm.triton_utils import triton,tl

from draft_order import SHARD,VOCAB,order

WIDTHS=(8192,16384,24576,32768,40960,49152,57344,61440,65536,75776,81920,98304)


def plan(width):
    # All ASCII and Cyrillic including partial UTF-8 bytes from shard 0.
    # At width 75776, also all such tokens from shard 1. Both preserve
    # every special token on the second shard.
    left=94208 if width in (61440,75776) else width
    return left,2*width-left


def balance(rows,rank,width):
    left,right=plan(width)
    assert rows.shape[0]==(left,right)[rank]
    if left==right:
        return rows
    # One exchange at initialization only. Never transfer model inputs or
    # modify the source head. Both ranks agree on the new order before capture.
    from vllm.distributed import get_tp_group
    group=get_tp_group()
    assert group.world_size==2 and rank==group.rank_in_group
    count=left-width
    if not rank:
        extra=rows[width:].contiguous()
    else:
        extra=rows.new_empty((count,*rows.shape[1:]))
    group.broadcast(extra,src=0)
    return rows[:width].clone() if not rank else torch.cat((extra,rows),0)


def indices(width,dev,ordering):
    if width not in WIDTHS:
        raise ValueError("unapproved draft width")
    # Keep weights ordered as in each TP shard. Only the projection result is remapped.
    sizes=plan(width)
    parts=[sorted(x[:n]) for x,n in zip(ordering,sizes,strict=True)]
    for rank,ids in enumerate(parts):
        if not (len(set(ids))==sizes[rank] and min(ids)>=rank*SHARD and max(ids)<(rank+1)*SHARD):
            raise ValueError("invalid proposal indices")
    if len(parts)!=2 or parts[1][-276:]!=list(range(248044,VOCAB)):
        raise ValueError("invalid proposal special tokens")
    selected=torch.tensor(parts[0]+parts[1],dtype=torch.long,device=dev)
    table=torch.full((VOCAB,),-1,dtype=torch.int32,device=dev)
    table[selected]=torch.arange(2*width,dtype=torch.int32,device=dev)
    return selected,table


def make_local(head,width,ordering):
    rank=head.tp_rank
    w=head.weight
    scale=head.weight_scale
    if not (head.tp_size==2 and rank in (0,1) and head.org_vocab_size==VOCAB and
            head.shard_indices.org_vocab_start_index==SHARD*rank and
            head.shard_indices.org_vocab_end_index==SHARD*(rank+1) and
            not head.shard_indices.num_org_vocab_padding and
            tuple(w.shape)==(2048,SHARD) and w.t().is_contiguous() and
            tuple(scale.shape) in ((SHARD,),(SHARD,1)) and w.is_cuda and
            w.dtype==torch.float8_e4m3fn and scale.dtype==torch.float32 and
            head.input_scale is None and getattr(head,"bias",None) is None):
        raise RuntimeError("unexpected proposal head")
    wanted,table=indices(width,w.device,ordering)
    left,right=plan(width)
    local=wanted.narrow(0,rank*left,(left,right)[rank])-SHARD*rank
    b=balance(w.t().view(torch.uint8).index_select(0,local),rank,width).view(w.dtype).t()
    bs=balance(scale.index_select(0,local),rank,width)
    kernel=copy.copy(head.quant_method.fp8_linear)
    if getattr(kernel,"logical_output_size",None) is not None:
        if kernel.logical_output_size!=SHARD:
            raise RuntimeError("unexpected head padding")
        kernel.logical_output_size=width
    return SimpleNamespace(weight=b,weight_scale=bs,input_scale=None,
                           kernel=kernel,index=table,local=local,width=width)


@torch.no_grad()
def prepare(head,target,width,tile=None):
    if head is None or head is target or target.weight.dtype!=torch.bfloat16 or (
            head.weight.data_ptr()==target.weight.data_ptr()):
        raise RuntimeError("expected separate MTP projection")
    short=make_local(head,width,order())
    # Any unsupported backend/layout fails here before the service is accepted.
    for m in (1,4):
        x=torch.arange(m*2048,device=head.weight.device,dtype=torch.float32)
        x=((x*0.00391).sin()*.25).reshape(m,2048).bfloat16()
        ref=head.quant_method.apply(head,x).index_select(1,short.local)
        ref=balance(ref.t().contiguous(),head.tp_rank,width).t()
        actual=short.kernel.apply_weights(short,x)
        if (actual.dtype!=torch.bfloat16 or actual.shape!=(m,width) or
                not torch.equal(ref.view(torch.int16),actual.view(torch.int16)) or
                not torch.isfinite(actual).all()):
            raise RuntimeError("proposal rows failed reference test")
    if tile:
        from draft_rescore import prepare_sparse
        prepare_sparse(short,head.tp_rank,tile)
    head._q4_short=short
    print("Q4_SHORT_READY",head.tp_rank,width,flush=True)


@triton.jit
def _extend(X,M,Y,SIZE:tl.constexpr,LENGTH:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    ids=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    idx=tl.load(M+ids,ids<SIZE,-1)
    value=tl.load(X+row*LENGTH+idx,idx>=0,float("-inf"))
    tl.store(Y+row*SIZE+ids,value,ids<SIZE)


def expand(logits,index):
    batch,length=logits.shape
    assert logits.is_contiguous() and index.shape==(VOCAB,) and index.is_contiguous()
    out=logits.new_empty((batch,VOCAB))
    _extend[(batch,triton.cdiv(VOCAB,1024))](logits,index,out,VOCAB,length,1024,num_warps=4)
    return out


def propose(processor,head,hidden):
    from vllm.distributed import tensor_model_parallel_all_gather
    if (processor.org_vocab_size!=VOCAB or processor.logits_as_input or
            processor.soft_cap is not None or processor.scale!=1. or
            hidden.ndim!=2 or hidden.shape[0]==0 or hidden.dtype!=torch.bfloat16):
        return processor(head,hidden)
    short=head._q4_short
    if hidden.shape[0]==1 and getattr(short,"tile",None):
        from draft_rescore import compact,restore
        packet=compact(hidden.contiguous(),short.weight.t(),short.weight_scale,
                       short.integer,short.tile)
        joined=tensor_model_parallel_all_gather(packet,dim=-1)
        return restore(joined.contiguous(),short.index,short.width,short.tile)
    local=short.kernel.apply_weights(short,hidden)
    joined=tensor_model_parallel_all_gather(local,dim=-1)
    # This is the single input to gumbel_sample and the verifier's logits cache.
    # No proposal renormalization is applied outside vLLM.
    return expand(joined.contiguous(),short.index)
