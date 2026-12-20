"""Overlap a partial TP2 expert reduction, with a full-width BF16 router."""
import torch
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context

from gdn_mirror import transfer
import overlap

_SIDE = {}
_STATS = {}
_VALID = set()
_CHECKED = set()
_DISABLED = False


class Pending:
    def __init__(self,block,x,index):
        self.block,self.x,self.index = block,x,index


def produce(block,x,index,required):
    # Only ordinary single-sequence prefill on the reviewed decoder. Keep
    # every call on vLLM during compile, graphs, profiles, and mixed batches.
    if (not required or torch.compiler.is_compiling() or x.shape!=(6528,2048)
            or torch.cuda.is_current_stream_capturing()):
        return block(x)
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import _USE_LAYERNAME
    fc = get_forward_context()
    if (_DISABLED or not isinstance(fc.attn_metadata,dict) or
            (not _USE_LAYERNAME and fc.all_moe_layers is not None)):
        return block(x)
    # Anchor eligibility to the first GDN layer in the same decoder.
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import GDNAttentionMetadata
    m = next((v for v in fc.attn_metadata.values() if isinstance(v,GDNAttentionMetadata)),None)
    if (m is None or m.num_actual_tokens!=6528 or m.num_prefills!=1
            or m.num_decodes or m.spec_sequence_masks is not None):
        return block(x)
    if block not in _VALID:
        runner=block.experts
        method=runner.routed_experts.quant_method
        if (not 1<=index<39 or type(runner).__name__!="MoERunner" or method.is_monolithic
                or type(method).__name__!="Fp8MoEMethod" or type(runner.router).__name__!="FusedTopKRouter"
                or type(method.moe_kernel.fused_experts).__name__!="TritonExperts"
                or not runner.moe_config.skip_final_all_reduce or runner._fse_fuse_gate
                or block.shared_expert is None or block.replicate_shared_expert or block.is_sequence_parallel
                or block.shared_expert.down_proj.reduce_results or fc.dp_metadata is not None
                or runner.gate is None or x.dtype!=torch.bfloat16
                or block.gate.weight.shape!=(256,2048)):
            raise RuntimeError("unrecognized MoE path")
        _VALID.add(block)
    return Pending(block,x,index)


def route(block, x):
    runner = block.experts
    shared = block.shared_expert(x)
    logits = runner.gate(x)[0]
    weights,ids=runner.router.select_experts(
        hidden_states=x,router_logits=logits,
        topk_indices_dtype=runner._quant_method.topk_indices_dtype,input_ids=None)
    return shared,weights,ids


def part(block, x, state, sl):
    shared,weights,ids = state
    output = block.experts.routed_experts.forward_modular(
        x=x[sl],topk_weights=weights[sl],topk_ids=ids[sl])
    return shared[sl]+output


def compute(comm, module, state, item, injection, width, x, ahead=None):
    block = item.block
    ctx = route(block,x)
    head = part(block,x,ctx,slice(0,width))
    peer = torch.empty_like(head)
    combined = torch.empty_like(x)
    stream = torch.cuda.current_stream()
    side = _SIDE[x.device]
    side.wait_stream(stream)
    try:
        transfer(comm,head,peer,side)
        tail = part(block,x,ctx,slice(width,None))
        combined[width:].copy_(tail)
    finally:
        stream.wait_stream(side)
    torch.add(head,peer,out=combined[:width])
    return overlap.apply_tp(module,state,combined,injection,True,ready=width,ahead=ahead),head,tail


def consume(module,state,item,injection,required,verify,ahead=None):
    global _DISABLED
    if not isinstance(item,Pending):
        return overlap.apply_tp(module,state,item,injection,required)
    comm = get_tp_group().device_communicator.pynccl_comm
    assert required and comm is not None and not comm.disabled and comm.world_size==2
    x=item.x
    if x.device not in _SIDE:
        _SIDE[x.device]=torch.cuda.Stream(device=x.device)
    if not verify and item.block in _CHECKED:
        return compute(comm,module,state,item,injection,1920,x,ahead)[0]
    ctx = get_forward_context()
    before = ctx.moe_layer_index
    work = x.clone()
    t0,t1 = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    t0.record()
    real = item.block(work)
    ref = overlap.apply_tp(module,state,real,injection,True)
    t1.record()
    if before!=ctx.moe_layer_index:
        raise RuntimeError("unexpected implicit expert indexing")
    if not verify:
        # Keep the reference on the first observation of each layer and
        # disable the split on both ranks on the first unequal bit.
        out = compute(comm,module,state,item,injection,1920,x)[0]
        diff = torch.stack([torch.count_nonzero(a.view(torch.int16)!=b.view(torch.int16))
                            for a,b in zip(ref,out,strict=True)]).to(torch.int32)
        count = comm.all_reduce(diff,stream=torch.cuda.current_stream()).tolist()
        if any(count):
            print("Q4_EXPERT_FAILED",comm.rank,item.index,*count,flush=True)
            _DISABLED = True
        else:
            _CHECKED.add(item.block)
            if len(_CHECKED)==38:
                print("Q4_EXPERT_READY",comm.rank,38,1920,flush=True)
        return ref
    first = _STATS.get(1920,[0])[0] < 114
    for width in ((1152,1536,2176,2432,1920) if first else (1920,)):
        work=x.clone()
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        out,head,tail=compute(comm,module,state,item,injection,width,work)
        b.record()
        pairs=[(real[:width],head),(real[width:],tail),*zip(ref,out,strict=True)]
        diff=torch.stack([torch.count_nonzero(u.view(torch.int16)!=v.view(torch.int16)) for u,v in pairs]).tolist()
        s = _STATS.setdefault(width,[0]*9)
        s[0]+=1
        s[1]+=sum(u.numel() for u,v in pairs)
        for i,k in enumerate(diff):
            s[i+2]+=k
        if s[0]>38:
            s[7]+=round(t0.elapsed_time(t1)*1000)
            s[8]+=round(a.elapsed_time(b)*1000)
        if s[0]<3 or s[0]%38==0:
            print("Q4_EXPERT_STATS",comm.rank,width,*s,flush=True)
    return ref
