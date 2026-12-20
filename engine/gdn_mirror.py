"""Evaluate the other shard's prefill from its weights and a private initial row.

Only the original local forward may write paged state. Never reuse a peer
output, hidden state or convolution history between requests.
"""
import os
import torch
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    gather_initial_states, gdn_prefill_conv, gdn_prefill_conv_supported,
    is_conv_state_dim_first, fla_chunk_gated_delta_rule)

_GDN_PANELS=os.getenv('Q4_GDN_PANELS')
_BANK = {}
_SIDE = {}
_VERIFIED = {}
_META = {}
_CHECKED = set()
_ENABLED = None
_PREFIX = 4480  # plain suffix of 2048 BF16 rows on both cards


def transfer(comm, send, recv, stream):
    assert send.is_contiguous() and recv.is_contiguous() and send.dtype == recv.dtype
    assert send.numel() == recv.numel() and comm.world_size == 2
    comm.group_start()
    try:
        comm.send(send, 1-comm.rank, stream)
        comm.recv(recv, 1-comm.rank, stream)
    finally:
        comm.group_end()


def receive(comm, t):
    """No dtype conversion on the wire, including for FP8 and transposed scales."""
    raw = t.contiguous().reshape(-1).view(torch.uint8)
    buf = torch.empty_like(raw)
    transfer(comm, raw, buf, torch.cuda.current_stream())
    value = buf.view(t.dtype).view(t.shape)
    if value.stride() == t.stride():
        return value
    return torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(value)


class Weights:
    def __init__(self, layer, comm):
        def weight(op, n):
            assert op.weight.shape==(n,2048) and op.weight.dtype==torch.bfloat16
            assert op.bias is None and type(op.quant_method).__name__=="UnquantizedLinearMethod"
            return receive(comm, op.weight)
        self.qkvz = weight(layer.in_proj_qkvz,6144)
        self.ba = weight(layer.in_proj_ba,32)
        self.out = weight(layer.out_proj,2048)
        self.conv = receive(comm, layer.conv1d.weight).view(4096, 4)
        self.A = receive(comm, layer.A_log)
        self.dt = receive(comm, layer.dt_bias)
        self.zero = torch.zeros(1, device=comm.device, dtype=torch.int32)
        # Gated norm is replicated in vLLM; check equality before sharing it.
        w = layer.norm.weight
        peer = receive(comm, w)
        if not torch.equal(w.view(torch.uint8),peer.view(torch.uint8)) or layer.norm.bias is not None:
            raise RuntimeError("expected replicated RMSNorm weights")


def start(comm, layer, m, side):
    conv, ssm = layer.kv_cache
    prev = gather_initial_states(ssm, m.prefill_state_indices, m.prefill_has_initial_state)
    history = gather_initial_states(conv, m.non_spec_state_indices_tensor, m.has_initial_state)
    left = prev.view(torch.uint8).reshape(-1)
    right = history.view(torch.uint8).reshape(-1)
    send = torch.cat((left,right))
    recv = torch.empty_like(send)
    state = recv[:left.numel()].view(ssm.dtype).view(prev.shape)
    window = recv[left.numel():].view(conv.dtype).view(history.shape)
    if not is_conv_state_dim_first():
        window = window.transpose(-1,-2)
    side.wait_stream(torch.cuda.current_stream())
    transfer(comm, send, recv, side)
    return send, state, window


def sequence(device,n):
    if (device,n) not in _META:
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices, prepare_chunk_offsets)
        assert n%64==0
        cu = torch.tensor([0,n],dtype=torch.int32,device="cpu")
        _META[device,n] = (cu.to(device), prepare_chunk_indices(cu,64).to(device),
                           prepare_chunk_offsets(cu,64).to(device))
    return _META[device,n]


def other(layer, w, full, m, h, window, prefix, mixed=None):
    x = full[:prefix]
    cu,ix,off = sequence(x.device,x.shape[0])
    if mixed is None:
        mixed = torch.nn.functional.linear(x,w.qkvz)
    else:
        assert mixed.shape==(prefix,6144)
    b, a = torch.nn.functional.linear(full,w.ba)[:prefix].chunk(2,dim=-1)
    qkv, z = mixed.split((4096,2048),dim=-1)
    assert gdn_prefill_conv_supported(qkv,w.conv,window,128,128)
    q, k, v, g, beta = gdn_prefill_conv(
        qkv, w.conv, window, query_start_loc=cu,
        cache_indices=w.zero, has_initial_state=m.has_initial_state,
        a=a, b=b, A_log=w.A, dt_bias=w.dt, num_k_heads=8,
        head_dim=128, output_g_exp=False, beta_scale=layer.beta_scale, null_block_id=None)
    rows, _ = fla_chunk_gated_delta_rule(
        q=q[None], k=k[None], v=v[None], g=g[None], beta=beta[None],
        initial_state=h, output_final_state=True, cu_seqlens=cu,
        chunk_indices=ix, chunk_offsets=off,
        use_qk_l2norm_in_kernel=False)
    core = rows.squeeze(0)
    layer._rms_norm_gated_cuda(core,z.view(x.shape[0],16,128),core)
    return torch.nn.functional.linear(core.flatten(-2),w.out)


def split(comm, layer, x, m, h, window, local, side, prefix, raw=False, projected=None):
    if prefix == x.shape[0]:
        return local+other(layer,_BANK[layer],x,m,h,window,prefix)
    from overlap import packed_panels
    import exact_tp
    stream = torch.cuda.current_stream()
    end = local[prefix:]
    if raw:
        wire,recv = end,torch.empty_like(end)
    else:
        buffers = packed_panels(comm,end,[slice(0,end.shape[0])],stream)
        if buffers is None:
            return None
        wire,recv,groups = buffers[0]
    side.wait_stream(stream)
    try:
        transfer(comm, wire, recv, side)
        early = other(layer,_BANK[layer],x,m,h,window,prefix,projected)
        total = torch.empty_like(local)
        torch.add(local[:prefix],early,out=total[:prefix])
    finally:
        stream.wait_stream(side)
    if raw:
        torch.add(end,recv,out=total[prefix:])
        return total
    exact_tp.check(exact_tp._lib.add_bf16(recv.data_ptr(),end.data_ptr(),total[prefix:].data_ptr(),
                                           groups,stream.cuda_stream))
    return total


def verification(comm,layer,x,m,h,window,local,side):
    stream = torch.cuda.current_stream()
    ref = comm.all_reduce(local,stream=stream)
    first = _VERIFIED.get(3968,[0])[0] < 90
    # In the diagnostic identifier, add 10000 for the plain BF16 suffix.
    for variant in ((6528,3584,4480,13968,14480,14608,3968) if first else (14480,3968)):
        prefix = variant%10000
        # gdn_prefill_conv writes the private window. Each test needs a fresh one.
        hist = window.clone(memory_format=torch.preserve_format)
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record(stream)
        out = split(comm,layer,x,m,h,hist,local,side,prefix,variant>=10000)
        b.record(stream)
        stats = _VERIFIED.setdefault(variant,[0,0,0,0,0,0])
        stats[0] += 1
        if out is not None:
            v = ref.view(torch.int16)!=out.view(torch.int16)
            stats[1]+=v.numel()
            stats[2]+=int(torch.count_nonzero(v[:prefix]))
            stats[3]+=int(torch.count_nonzero(v[prefix:]))
            if stats[0]>30:
                stats[4]+=round(1000*a.elapsed_time(b))
        else:
            stats[5]+=1
        if stats[0]<=2 or stats[0]%30==0:
            print("Q4_MIRROR",comm.rank,variant,*stats,flush=True)
    return ref,False

def eligible(layer,x,index):
    if (torch.compiler.is_compiling() or x.shape[0]!=6528 or index>=40
            or torch.cuda.is_current_stream_capturing()):
        return None
    raw = get_forward_context().attn_metadata
    m = raw.get(layer.prefix) if isinstance(raw,dict) else None
    if (m is None or m.num_actual_tokens!=x.shape[0] or m.num_prefills!=1
            or m.num_decodes or m.spec_sequence_masks is not None
            or m.non_spec_state_indices_tensor is None
            or m.non_spec_state_indices_tensor.shape!=(1,)
            or m.prefill_state_indices is None or m.prefill_state_indices.shape!=(1,)):
        return None
    return m


def check_layer(layer,x,comm):
    if (comm is None or comm.disabled or comm.world_size!=2 or comm.device!=x.device
            or x.dtype!=torch.bfloat16 or x.shape[1]!=2048 or layer.tp_size!=2
            or layer.disable_tp_for_ba_proj or layer.use_replayssm or layer.gqa_interleaved_layout
            or layer.gdn_prefill_backend!="triton" or layer.out_proj.reduce_results
            or layer.num_k_heads!=16 or layer.num_v_heads!=32
            or not layer.enable_fused_gdn_spec_decode or layer.head_k_dim!=128 or layer.head_v_dim!=128 or layer.conv1d.bias is not None
            or layer.activation not in ("silu", "swish") or layer.out_proj.bias is not None
            or torch.cuda.get_device_capability(x.device)!=(8,9)):
        raise RuntimeError("unrecognized GDN configuration")


def mirror(layer,x,index,verify,packed=False,ahead=None):
    global _ENABLED
    m = eligible(layer,x,index)
    if m is None or _ENABLED is False:
        return layer(hidden_states=x), True
    comm = get_tp_group().device_communicator.pynccl_comm
    stream = torch.cuda.current_stream()
    if _ENABLED is None:
        check_layer(layer,x,comm)
        # About 965 MiB of replicated weights. Reserve headroom for the
        # transient row buffers and graphs. Both ranks take the same path.
        free = torch.cuda.mem_get_info(x.device)[0]
        short = torch.tensor([int(free < 2304*2**20)],device=x.device,dtype=torch.int32)
        _ENABLED = not comm.all_reduce(short,stream=stream).item()
        if not _ENABLED:
            print("Q4_MIRROR_SKIPPED",comm.rank,"headroom",flush=True)
            return layer(hidden_states=x), True
    if layer not in _BANK:
        check_layer(layer,x,comm)
        _BANK[layer] = Weights(layer,comm)
    if x.device not in _SIDE:
        _SIDE[x.device] = torch.cuda.Stream(device=x.device)
    side = _SIDE[x.device]
    assert side != stream
    local_rows=peer_rows=None
    if ahead is not None:
        assert packed and not verify
        local_rows,peer_rows=ahead.finish(layer,x,comm)
    try:
        # Keep send alive on this stream until NCCL finishes on the side stream.
        send,h,window = start(comm,layer,m,side)
        if local_rows is None:
            local = layer(hidden_states=x)
        else:
            local = layer.forward_cuda(x,precomputed_qkvz=local_rows)
    finally:
        stream.wait_stream(side)
    if verify:
        return verification(comm,layer,x,m,h,window,local,side)
    if _GDN_PANELS and layer in _CHECKED:
        from gdn_panels import Pending
        assert packed and peer_rows is None
        return Pending(comm,layer,x,m,h,window,local,side), False
    prefix = 3968 if packed else _PREFIX
    total = split(comm,layer,x,m,h,window,local,side,prefix,raw=not packed,projected=peer_rows)
    if total is None:
        return local,True
    if layer not in _CHECKED:
        # Use the stock sum on the first full prefill per layer. Any mismatch
        # permanently disables this path on *both* ranks for this process.
        ref = comm.all_reduce(local,stream=stream)
        diff = torch.count_nonzero(ref.view(torch.int16)!=total.view(torch.int16))
        diffs = comm.all_reduce(diff.to(torch.int32).reshape(1),stream=stream).item()
        if diffs:
            print("Q4_MIRROR_FAILED",comm.rank,index,diffs,flush=True)
            _ENABLED = False
        else:
            _CHECKED.add(layer)
            if len(_CHECKED)==30:
                print("Q4_MIRROR_READY",comm.rank,len(_CHECKED),prefix,flush=True)
        return ref, False
    return total, False
