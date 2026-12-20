"""Inspect one warm, local, single-request admission and the corresponding prefill rows."""
from collections import Counter
import json
from contextvars import ContextVar

_STATS=Counter()


def show(event,**fields):
    _STATS[event]+=1
    n=_STATS[event]
    if n<=12 or n%32==0:
        print("Q4_TAIL",event,n,json.dumps(fields,sort_keys=True,separators=(",",":")),flush=True)


def profile(scheduler,r,hit,start,tokens,first,external,replay):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    if not (start>=8192 and start%128==0 and 128<=first<tokens<=1024
            and r.num_tokens==r.num_prompt_tokens==start+tokens and hit is not None
            and (r.num_tokens-1)//2176==start//2176):
        return
    kv=scheduler.kv_cache_manager
    pool=kv.block_pool
    all_groups=kv.coordinator.single_type_managers
    groups=[m for m in all_groups if type(m) is MambaManager]
    layout=[]
    for m in groups:
        gid=m.kv_cache_group_id
        a=hit.blocks[gid]
        layout.append((gid,len(a),sum(not b.is_null for b in a),
                       a[-1].block_hash_num_tokens if a else None,m.block_size,
                       m.cache_hit_alignment_tokens,m.prefill_checkpoint_alignment,
                       m.num_speculative_blocks,m.has_prefill_checkpoint_blocks,
                       len(m.req_to_blocks.get(r.request_id,()))))
    show("split",start=start,tokens=tokens,first=first,ext=external,replay=replay,
         junction=r.shared_prefix_boundary,hit_groups=layout,status=r.status.name,
         hash=pool.hash_block_size,ahead=pool.num_hash_lookahead_tokens,
         align=scheduler.mamba_prefill_checkpoint_alignment,
         waiting=len(scheduler.waiting),running=len(scheduler.running),
         pool=pool.get_num_free_blocks(),n_groups=len(all_groups))


def notify(scheduler_output,input_batch,batch_desc,attn_metadata,ctx,config):
    if (input_batch.num_reqs!=1 or not scheduler_output.scheduled_new_reqs
            or input_batch.num_tokens<128 or input_batch.num_tokens>1024):
        return
    req=scheduler_output.scheduled_new_reqs[0]
    start=req.num_computed_tokens
    if start<8192:
        return
    by_group=[]
    for gid in ctx.mamba_group_ids:
        group=config.kv_cache_groups[gid]
        seen=Counter()
        for name in group.layer_names:
            meta=attn_metadata.get(name)
            seen[type(meta).__name__]+=1
        by_group.append([gid,dict(seen)])
    show("worker",start=start,tokens=input_batch.num_tokens,
         mode=batch_desc.cg_mode.name,padded=input_batch.num_tokens_after_padding,
         seq=int(input_batch.seq_lens_cpu_upper_bound[0]),groups=by_group,
         marker=getattr(req,"q4_tag",None)==start)


def rows(builder,seq_lens,queries,indices,cols):
    if len(queries)!=1 or not 128<=queries[0]<=1024:
        return
    start=seq_lens[indices[0]]-queries[0]
    if start>=8192:
        show("meta",start=start,tokens=queries[0],idx=indices[0],
             block=builder.kv_cache_spec.block_size,align=builder.checkpoint_alignment,
             col=cols[0])


_PAGE=2176
_STEP=128
_ACTIVE=ContextVar("q4_inline_checkpoint",default=None)
_READY=False


def require(ok,where):
    if not ok:
        raise RuntimeError("inline checkpoint invariant: "+where)


def candidate(scheduler,r,hit,start,tokens,first,external,replay):
    """Eligible only for a fresh local admission. No pending state between iterations."""
    if not (128<tokens<=2048 and start>=8192 and start%_STEP==0 and start%_PAGE
            and 128<=first<tokens and first%_STEP==0
            and start//_PAGE==(start+tokens)//_PAGE and not external and not replay
            and not scheduler.running and len(scheduler.waiting)==1 and scheduler.connector is None
            and scheduler.aux_output_connector is None and not scheduler.is_encoder_decoder
            and scheduler.mamba_prefill_checkpoint_alignment in (64,128)
            and scheduler.mamba_has_prefill_checkpoint_blocks
            and scheduler.mamba_partial_cache_hit and scheduler.mamba_shared_prefix_checkpoint
            and r.num_tokens==r.num_prompt_tokens==start+tokens and hit is not None
            and not r.num_computed_tokens and not r.num_preemptions and not r.num_in_flight_tokens
            and not r.mm_features and not r.resumable and r.prompt_embeds is None
            and r.kv_transfer_params is None and r.lora_request is None
            and not r.has_encoder_inputs and not r.replay_start
            and r.shared_prefix_boundary<=start):
        return None
    from vllm.v1.request import RequestStatus
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import get_reusable_prefix_length
    if r.status!=RequestStatus.WAITING:
        return None
    kv=scheduler.kv_cache_manager
    pool=kv.block_pool
    mark=start+first
    if (pool.hash_block_size!=_STEP or pool.enable_kv_cache_events or not pool.enable_caching
            or pool.get_num_free_blocks()<128 or mark>len(r.block_hashes)*_STEP
            or mark!=get_reusable_prefix_length(start+tokens,pool.num_hash_lookahead_tokens,_STEP)):
        return None
    k=start//_PAGE
    groups=[]
    for group,m in enumerate(kv.coordinator.single_type_managers):
        if not isinstance(m,MambaManager):
            continue
        a=hit.blocks[group]
        if (type(m) is not MambaManager or group!=m.kv_cache_group_id
                or m.block_pool is not pool or m.block_size!=_PAGE or m.dcp_world_size!=1
                or not m.prefix_caching or not m.enable_caching or not m.has_prefill_checkpoint_blocks
                or m.cache_hit_alignment_tokens!=_STEP or m.prefill_checkpoint_alignment is None
                or first%m.prefill_checkpoint_alignment or m.records_new_block_ids
                or m.req_to_blocks.get(r.request_id) or r.request_id in m._allocated_block_reqs
                or len(a)!=k+1 or not all(b is pool.null_block for b in a[:k])
                or a[k].is_null or a[k].block_hash_num_tokens!=start
                or a[k].block_hash in m.cached_blocks_this_step):
            return None
        groups.append((group,a[k].block_id))
    return (start,start+tokens,mark,tuple(groups)) if len(groups)==4 else None


def allocate(kv,r,plan,start,end):
    """After the ordinary CoW, back each unused k-1 with one reserved private page."""
    left,right,mark,groups=plan
    k=left//_PAGE
    require((left,right)==(start,end) and right==r.num_prompt_tokens,"schedule")
    pool=kv.block_pool
    rid=r.request_id
    outputs=[]
    for gid,source in groups:
        m=kv.coordinator.single_type_managers[gid]
        a=m.req_to_blocks[rid]
        require(len(a)==k+1+m.num_speculative_blocks and a[k-1] is pool.null_block
                and a[k].block_id!=source and not a[k].is_null and a[k].ref_cnt==2
                and a[k].block_hash is None and rid not in m._checkpoints
                and m._req_chunk_ranges.get(rid)==(left,right)
                and any(src.block_id==source and dst is a[k] for src,dst in m._pending_cow_copies),
                "private CoW")
        outputs.append((m,a))
    require(pool.get_num_free_blocks()>=len(outputs),"reservation")
    new=pool.get_new_blocks(len(outputs))
    for (m,a),page in zip(outputs,new,strict=True):
        require(page.ref_cnt==1 and not page.is_null and page.block_hash is None,"fresh page")
        a[k-1]=page
        m._checkpoints[rid]=(mark,k-1)


def pack(kv,data,plan):
    left,right,mark,groups=plan
    require(data.num_computed_tokens==left and data.prompt_len==right,"new request")
    destinations=[]
    col=left//_PAGE-1
    for gid,source in groups:
        m=kv.coordinator.single_type_managers[gid]
        b=m.req_to_blocks[data.req_id][col]
        ids=data.block_ids[gid]
        require(b.block_hash_num_tokens==mark and b.block_hash in m.cached_blocks_this_step
                and m._mid_block_states[data.req_id].get(col)==mark
                and ids[col]==b.block_id and len({0,source,b.block_id,ids[col+1]})==4,
                "checkpoint key")
        destinations.append((gid,b.block_id))
    return (left,right,mark,tuple(destinations))


def ticket(requests,batch,desc,ctx):
    """The pinned NewRequestData carries this step's explicit tag through pickle."""
    selected=[]
    for req in requests:
        # GPU warmup builds NewRequestData directly, outside the scheduler.
        # Only context warmup has a positive hit. A real long admission must
        # carry an explicit tag even when its value is None.
        if not hasattr(req,"q4_inline") and (req.num_computed_tokens==0
                or req.req_id.startswith("_context_warmup_")):
            continue
        require(hasattr(req,"q4_inline"),"missing admission tag")
        if req.q4_inline is not None:
            selected.append((req,req.q4_inline))
    if not selected:
        return None
    require(len(selected)==len(requests)==batch.num_reqs==1 and desc.num_ubatches==1,
            "single local admission")
    req,plan=selected[0]
    start,end,mark,targets=plan
    k=start//_PAGE
    require(batch.req_ids[0]==req.req_id and batch.has_prefill and not batch.num_draft_tokens
            and req.num_computed_tokens==start and req.prompt_len==end
            and batch.num_tokens==end-start and int(batch.seq_lens_cpu_upper_bound[0])==end
            and sorted(ctx.mamba_group_ids)==[g for g,_ in targets]
            and 128<end-start<=2048 and start%_STEP==0 and start%_PAGE and end//_PAGE==k
            and start<mark<end and mark%_STEP==0 and end-mark<=_STEP,"worker shape")
    for gid,physical in targets:
        row=req.block_ids[gid]
        require(row[k-1]==physical and len({0,physical,row[k]})==3,"worker columns")
    require(_ACTIVE.get() is None,"nested")
    return plan


def override(builder,seq_lens,queries,indices,cols,offsets):
    plan=_ACTIVE.get()
    if plan is None:
        return
    start,end,mark,_=plan
    require(indices==[0] and queries==[end-start] and seq_lens[0]==end
            and builder.kv_cache_spec.block_size==_PAGE
            and builder.checkpoint_alignment and (mark-start)%builder.checkpoint_alignment==0
            and cols==[-1] and offsets==[0],"metadata")
    cols[0]=start//_PAGE-1
    offsets[0]=mark-start


def prepare(fn,plan,verify,*args,**kwargs):
    token=_ACTIVE.set(plan)
    try:
        meta=fn(*args,**kwargs)
        confirm(plan,args[5],meta,verify)
        return meta
    finally:
        _ACTIVE.reset(token)


def confirm(plan,config,metadata,verify):
    """Validate metadata for every layer before any kernel can run."""
    global _READY
    start,end,mark,targets=plan
    all_seen=set()
    for gid,physical in targets:
        seen=set()
        for name in config.kv_cache_groups[gid].layer_names:
            info=metadata[name]
            if id(info) in seen:
                continue
            seen.add(id(info))
            cp=info.checkpoint
            require(cp is not None and cp.offsets==[mark-start] and cp.query_lens==[end-start],
                    "backend checkpoint")
            if verify or not _READY:
                require(cp.state_indices.tolist()==[physical] and cp.checkpoint_offsets.tolist()==[mark-start],
                        "physical destination")
        require(bool(seen),"empty cache group")
        all_seen.update(seen)
    if verify or not _READY:
        from vllm.distributed import get_tensor_model_parallel_rank
        rank=get_tensor_model_parallel_rank()
        if not _READY:
            print("Q4_INLINE_READY",rank,len(targets),len(all_seen),flush=True)
            _READY=True
        if verify:
            print("Q4_INLINE_PROOF",rank,end-start,mark-start,len(targets),len(all_seen),flush=True)
