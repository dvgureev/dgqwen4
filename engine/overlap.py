"""Two-rank prefill. Exchange packed slices while mixing completed rows."""
import os
import torch
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm, hc_silu
from vllm.models.qwen4_exp.nvidia.ops.hc import _hc_combine_norm_kernel
import ada_hc
import exact_tp

_GDN_PANELS = os.getenv("Q4_GDN_PANELS")
_PANEL = os.getenv("Q4_LT_PANEL")
_VERIFY = os.getenv('Q4_OVERLAP_VERIFY')=='1'


def serial(block, state, injection, norm, down, up):
    residual, xn = hc_combine_norm(state, block, injection, norm, 1.e-6, 4)
    projected = torch.nn.functional.linear(xn, down)
    low = hc_silu(projected[:, :256], 4)
    return residual, ada_hc.mix(low, xn, up), projected[:, 256:260].contiguous()


_PROJECTION = {6528:2944,8192:2944,8704:3840}


def pieces(rows, count):
    # All panels use 128-row multiples so no extra work at tile boundaries.
    assert rows % 128 == 0 and rows >= 128 * count
    boundaries = [i * (rows // 128) // count * 128 for i in range(count+1)]
    return [slice(a,b) for a,b in zip(boundaries,boundaries[1:])]


def packed_panels(comm, x, parts, stream):
    assert exact_tp._group_bytes == 196
    flags = torch.zeros((len(parts), 4), dtype=torch.int32, device=x.device)
    send = torch.empty(x.numel() // 128 * 196, dtype=torch.uint8, device=x.device)
    recv = torch.empty_like(send)
    panels = []
    offset = 0
    for i, sl in enumerate(parts):
        groups = x[sl].numel() // 128
        flag = flags[i, 2 * comm.rank:]
        buf = send[offset:offset+groups*196]
        exact_tp.check(exact_tp._lib.pack_bf16(x[sl].data_ptr(), buf.data_ptr(), flag.data_ptr(),
                                                groups, stream.cuda_stream))
        panels.append((buf,recv[offset:offset+groups*196],groups))
        offset += groups*196
    limits = comm.all_reduce(flags, stream=stream).tolist()
    result = []
    for (a,b,groups), (bad0, bytes0, bad1, bytes1) in zip(panels,limits):
        tail = max(bytes0,bytes1)
        if bad0 or bad1 or tail > groups*16:
            return None
        size = (groups * 180 + tail + 255) & ~255
        assert size <= a.numel()
        result.append((a[:size],b[:size],groups))
    return result


def exchange(comm, x, state, injection, norm, down, up, side, count, projection='full', ready=0, ahead=None, replay=None):
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.data_ptr() % 8 == 0
    rows = x.shape[0]
    assert x.shape == (rows,2048) and state.shape == (rows,8192) and rows <= 32768
    assert injection.shape == (rows,4) and norm.shape == (8192,)
    assert state.stride(1) == 1 and injection.stride(1) == 1 and norm.is_contiguous()
    main = torch.cuda.current_stream()
    assert side != main and not torch.cuda.is_current_stream_capturing()
    assert ready%128==0 and 0<=ready<rows
    if replay is not None:
        assert ready and ahead is None and count==3 and projection=="aligned" and rows==6528
        parts=replay.parts(ready)
    elif ready:
        # The prefix already includes both shards. Only its suffix enters NCCL.
        parts = [slice(s.start+ready,s.stop+ready) for s in pieces(rows-ready,count-1)]
    else:
        parts = pieces(rows,count)
    choices=None
    if _PANEL and rows==6528 and projection=="aligned":
        import lt_panel
        choices=lt_panel.plans(comm,down)
    panels = packed_panels(comm,x,parts,main)
    if panels is None:
        if replay is not None:
            return None
        reduced=comm.all_reduce(x[ready:],stream=main)
        if ready:
            reduced=torch.cat((x[:ready],reduced))
        return serial(reduced,state,injection,norm,down,up)
    # Only the NCCL send/recv accesses tensors across streams. Both buffers
    # are allocated on main. Join it even on a failed kernel launch.
    side.wait_stream(main)
    events = []
    try:
        for send, recv, _ in panels:
            comm.group_start()
            try:
                comm.send(send,1-comm.rank,side)
                comm.recv(recv,1-comm.rank,side)
            finally:
                comm.group_end()
            events.append(side.record_event())
        residual = state.new_empty(state.shape)
        block = torch.empty_like(x)
        mix = torch.empty_like(x)
        inj = x.new_empty((rows,4))
        # Keep the projection shape fixed. cuBLAS may split K differently
        # at a different M, even when the exact same rows are requested.
        height = _PROJECTION[rows] if projection=="aligned" else rows
        buf = state.new_zeros((height,8192))
        if replay is not None:
            replay.fill(block)
            count=len(replay.heads)
            parts=replay.heads+parts
            events=[None]*count+events
            panels=[(None,None,0)]*count+panels
        elif ready:
            parts.insert(0,slice(0,ready))
            events.insert(0,None)
            panels.insert(0,(None,None,0))
        for sl, (_,peer,groups), done in zip(parts,panels,events,strict=True):
            if done is None:
                cur = x[sl] if replay is None else block[sl]
            else:
                main.wait_event(done)
                cur = block[sl]
                exact_tp.check(exact_tp._lib.add_bf16(peer.data_ptr(),x[sl].data_ptr(),cur.data_ptr(),
                                                       groups,main.cuda_stream))
            panel = slice(0,cur.shape[0]) if projection=="aligned" else sl
            xn = buf[panel]
            assert xn.shape[0]==cur.shape[0]
            _hc_combine_norm_kernel[(cur.shape[0]*4,)](
                cur,state[sl],injection[sl],None,None,norm,residual[sl],xn,
                2048,state.stride(0),injection.stride(0),0,8192,8192,
                2048,4,W_SHARED=False,EPS=1.e-6,BLOCK_SIZE=512,launch_pdl=False)
            if projection == "after":
                continue
            assert projection in ("full","aligned")
            if choices is not None:
                proj=lt_panel.linear(comm,choices,buf,down,cur.shape[0],_PANEL=="verify")
            else:
                proj = torch.nn.functional.linear(buf,down)[panel]
            low = hc_silu(proj[:, :256],4)
            mix[sl].copy_(ada_hc.mix(low,xn,up))
            inj[sl].copy_(proj[:,256:260])
            if ahead is not None:
                ahead.panel(mix,sl)
        if projection == "after":
            proj = torch.nn.functional.linear(buf,down)
            low = hc_silu(proj[:, :256],4)
            return residual,ada_hc.mix(low,buf,up),proj[:,256:260].contiguous()
        if replay is not None:
            return block,residual,mix,inj
        return residual,mix,inj
    finally:
        main.wait_stream(side)


_SIDE = {}
_ROUNDING = {}


def projection_shape(comm, rows):
    """Both TP ranks agree on the cuBLAS shape once per process and row count."""
    if rows not in _ROUNDING:
        height = _PROJECTION[rows]
        # Check independent, non-zero data even during the engine's dummy pass.
        rng = torch.Generator(device=comm.device)
        rng.manual_seed(85712 + comm.rank)
        def rand(*shape):
            return torch.randn(*shape,dtype=torch.bfloat16,device=comm.device,generator=rng)
        x = rand(rows,8192)
        w = rand(272,8192)*.01
        ref = torch.nn.functional.linear(x,w)[:height,:260]
        test = torch.nn.functional.linear(x[:height],w)[:,:260]
        diff = torch.count_nonzero(ref.view(torch.int16)!=test.view(torch.int16))
        diff = diff.to(torch.int32).reshape(1)
        total = comm.all_reduce(diff,stream=torch.cuda.current_stream()).item()
        _ROUNDING[rows] = "full" if total else "aligned"
        print("TP_HC_SHAPE",comm.rank,rows,_ROUNDING[rows],total,flush=True)
    return _ROUNDING[rows]
_verified = [0,0,0,0,0]


def apply_tp(module, state, x, injection, required, ready=0, ahead=None):
    """Own the TP sum and its consumer, or take the full vLLM route together."""
    if ready:
        if (not required or _VERIFY or torch.compiler.is_compiling() or x.shape!=(6528,2048)
                or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('invalid partial reduction')
    if not required:
        if _GDN_PANELS and not torch.compiler.is_compiling() and not isinstance(x,torch.Tensor):
            from gdn_panels import consume
            return consume(module,state,x,injection)
        return module.combine_and_mix(state,x,injection)
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_reduce
    if (torch.compiler.is_compiling() or x.shape[0] not in (6528,8192,8704)
            or torch.cuda.is_current_stream_capturing()):
        return module.combine_and_mix(state,tensor_model_parallel_all_reduce(x),injection)

    comm=get_tp_group().device_communicator.pynccl_comm
    if comm is None or comm.disabled or comm.world_size != 2 or x.device!=comm.device:
        raise RuntimeError("expected the pinned TP2 communicator")
    down=module.input_mix_weight_down_block_inject.weight
    up=module.input_mix_weight_up.weight
    norm=module.hc_norm.weight
    if (injection is None or down.shape!=(272,8192) or up.shape!=(8192,256)
            or norm.shape!=(8192,) or not module.use_combine
            or not module._use_hc_up_gate_mix_triton
            or any(t.dtype!=torch.bfloat16 or t.device!=x.device
                   for t in (state,injection,norm,down,up,x))):
        raise RuntimeError("unexpected HC inputs")
    dev=x.device.index
    if dev not in _SIDE:
        if torch.cuda.get_device_capability(dev)!=(8,9):
            raise RuntimeError("TP-HC overlap requires SM89")
        _SIDE[dev]=torch.cuda.Stream(device=dev)
    if not x.is_contiguous() or x.data_ptr()%8:
        x=x.clone(memory_format=torch.contiguous_format)
    projection=projection_shape(comm,x.shape[0])
    out=exchange(comm,x,state,injection,norm,down,up,_SIDE[dev],4,projection,ready,ahead)
    if _VERIFY:
        ref=module.combine_and_mix(state,comm.all_reduce(x,stream=torch.cuda.current_stream()),injection)
        _verified[0]+=1
        for i,(a,b) in enumerate(zip(ref,out)):
            _verified[1]+=a.numel()
            _verified[2+i]+=int(torch.count_nonzero(a.view(torch.int16)!=b.view(torch.int16)))
        if _verified[0]<3 or not _verified[0]%78:
            print("OVERLAP_STAT",comm.rank,*_verified,flush=True)
        return ref
    return out
