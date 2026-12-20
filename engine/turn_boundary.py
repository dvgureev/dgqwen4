"""Request a prefill checkpoint before a short final user turn on a long chat."""
import os

_SUFFIX=os.getenv("Q4_TURN_SUFFIX")=="1"
TOOL=13766
BREAKS=(271,845,1358)
FENCES=(71093,52451)
STEP=128
BLOCK=2176
WINDOW=2048
START=248045
END=248046
USER=846
ASSISTANT=74455
EOL=198
OPEN=248068
CLOSE=248069


def boundary(ids, length, hits, lookahead):
    # Work on only the end of one prompt. An embedded tool result and the
    # assistant's generated tokens are never considered a new user turn.
    if length<8192 or hits>=length-STEP or ids is None or len(ids)!=length:
        return 0
    tail=list(ids[-WINDOW:])
    if tail[-4:]==[START,ASSISTANT,EOL,OPEN]:
        end=WINDOW-4
    elif tail[-5:]==[START,ASSISTANT,EOL,OPEN,CLOSE]:
        end=WINDOW-5
    else:
        return 0
    if tail[end-2:end]!=[END,EOL]:
        return 0
    try:
        # Only the last complete message in this chat is eligible.
        i=end-1-tail[:end][::-1].index(START)
    except ValueError:
        return 0
    if tail[i:i+3]!=[START,USER,EOL] or i<2 or tail[i-2:i]!=[END,EOL]:
        return 0
    pos=length-WINDOW+i+3
    target=(pos-max(1,lookahead))//STEP*STEP
    latest=(length-max(1,lookahead))//STEP*STEP
    if hits>=target or target>=latest or target%BLOCK==0:
        return 0
    return target


def suffix(ids,length,hits,lookahead):
    """Offer one additional point, never a hit, on a long fresh prefill.

    Prefer a boundary following an embedded Markdown fence or a final
    paragraph break. A short tool result without a fence may fork at
    its role. Do not split ordinary short additions on an active chat.
    """
    if length<8192 or length-hits<=BLOCK or ids is None or len(ids)!=length:
        return 0
    tail=list(ids[-WINDOW:])
    if tail[-4:]==[START,ASSISTANT,EOL,OPEN]:
        end=WINDOW-4
    elif tail[-5:]==[START,ASSISTANT,EOL,OPEN,CLOSE]:
        end=WINDOW-5
    else:
        return 0
    if tail[end-2:end]!=[END,EOL]:
        return 0
    begin=0
    for j in range(end-3,-1,-1):
        if tail[j]==START:
            if j<2 or tail[j-2:j+3]!=[END,EOL,START,TOOL,EOL]:
                return 0
            begin=j+3
            break
        if tail[j]==END:
            return 0
    # Prefer the last fenced block end to paragraph breaks in the task.
    pivot=None
    for j in range(end-3,begin,-1):
        if tail[j] in BREAKS or (tail[j]==EOL and tail[j-1] in FENCES):
            if tail[j-1] in FENCES:
                pivot=j+1
                break
            if pivot is None:
                pivot=j+1
    if pivot is None:
        if not begin:
            return 0
        pivot=begin
    depth=max(1,lookahead)
    point=(length-WINDOW+pivot-depth)//STEP*STEP
    if hits>=point or point>=(length-depth)//STEP*STEP:
        return 0
    return point


def choose(pool,request,max_hit,hits,shared):
    # Match the default scheduler's full-block boundary for other traffic.
    fallback=shared//BLOCK*BLOCK
    if (pool.hash_block_size!=STEP or request.prompt_embeds is not None
            or request.mm_features or request.resumable or request.num_computed_tokens
            or request.num_tokens!=request.num_prompt_tokens
            or max_hit!=request.num_prompt_tokens-1
            or request.kv_transfer_params is not None):
        return fallback
    mark=boundary(request.prompt_token_ids,request.num_prompt_tokens,hits,
                  pool.num_hash_lookahead_tokens)
    if _SUFFIX and not mark and not shared:
        mark=suffix(request.prompt_token_ids,request.num_prompt_tokens,hits,
                    pool.num_hash_lookahead_tokens)
    if mark and mark<=len(request.block_hashes)*STEP:
        return mark
    return fallback


def publish(kv,request):
    """Expose the matching immutable attention rows at a completed GDN fork.

    The native full-attention path keeps just the last partial hash; any
    earlier one is dropped on promotion. Add a shorter alias on free *after*
    that promotion, only when this very page already has a longer matching key.
    No allocation, state copy, refcount or computed-token changes here.
    """
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager,MambaManager
    from vllm.v1.core.kv_cache_utils import get_block_hash,get_group_id
    from vllm.v1.request import RequestStatus
    mark=request.shared_prefix_boundary
    pool=kv.block_pool
    if (mark<=0 or mark%STEP or mark%BLOCK==0 or pool.hash_block_size!=STEP
            or pool.enable_kv_cache_events or not pool.enable_caching
            or request.kv_transfer_params is not None or request.resumable or request.mm_features
            or request.prompt_embeds is not None
            or request.status not in (RequestStatus.FINISHED_STOPPED,RequestStatus.FINISHED_LENGTH_CAPPED)
            or mark>=request.num_prompt_tokens
            or mark>request.num_computed_tokens-request.num_in_flight_tokens
            or mark>len(request.block_hashes)*STEP):
        return 0
    managers=kv.coordinator.single_type_managers
    m_ids=[m.kv_cache_group_id for m in managers if type(m) is MambaManager and m.enable_caching]
    key=request.block_hashes[mark//STEP-1]
    states=pool.get_cached_block(key,m_ids)
    if not states or any(b.block_hash_num_tokens!=mark for b in states):
        return 0
    added=0
    for m in managers:
        if (type(m) is not FullAttentionManager or not m.enable_caching or m.dcp_world_size!=1
                or m.block_pool is not pool or m.block_size!=BLOCK):
            continue
        group=m.kv_cache_group_id
        if pool.get_cached_block(key,[group]):
            continue
        blocks=m.req_to_blocks.get(request.request_id,())
        idx=mark//BLOCK
        if idx>=len(blocks):
            continue
        page=blocks[idx]
        end=page.block_hash_num_tokens
        if (page.is_null or page.ref_cnt<=0 or page.block_hash is None or end is None
                or not mark<end<=(idx+1)*BLOCK or end%STEP or end>len(request.block_hashes)*STEP
                or get_group_id(page.block_hash)!=group
                or get_block_hash(page.block_hash)!=request.block_hashes[end//STEP-1]):
            continue
        # The primary key is longer, so cache_partial_block only adds an alias.
        pool.cache_partial_block(request=request,block=page,num_tokens=mark,
                                 kv_cache_group_id=group,block_size=BLOCK)
        added+=1
    return added
