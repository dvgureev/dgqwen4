"""Panel-specific BF16 projection with a checked finite set of cuBLASLt plans."""
import torch
from lt_plan import Plan

_ROWS=(1536,1664,1920)
_KEY=(30,17,2,1,1,0,0)
_BANK={}
_FAILED=False
_STATS={}
_READY=set()


def plans(comm,weight):
    global _FAILED
    if _FAILED or weight.device in _BANK:
        return _BANK.get(weight.device)
    if not (torch.cuda.get_device_capability(weight.device)==(8,9)
            and weight.dtype==torch.bfloat16 and weight.shape==(272,8192)
            and weight.is_contiguous() and not weight.data_ptr()%256
            and not torch.cuda.is_current_stream_capturing()):
        return None
    choices={}
    try:
        scratch=torch.empty(32*1024**2,dtype=torch.uint8,device=weight.device)
        for n in _ROWS:
            p=Plan(n,272,8192,6528,scratch)
            choices[n]=(p,p.info.index((*_KEY,5*n//32)))
    except (RuntimeError,ValueError):
        _FAILED=True
        print("Q4_PANEL_FAILED",comm.rank,"plan",flush=True)
        return None
    _BANK[weight.device]=choices
    return choices


def linear(comm,choices,buf,weight,n,verify):
    global _FAILED
    def original():
        return torch.nn.functional.linear(buf,weight)[:n]
    if (_FAILED or choices is None or n not in choices or not weight.is_contiguous()
            or weight.data_ptr()%256 or buf.shape!=(2944,8192) or not buf.is_contiguous()
            or buf.data_ptr()%256 or torch.cuda.is_current_stream_capturing()):
        return original()
    plan,idx=choices[n]
    if plan.stream!=torch.cuda.current_stream():
        return original()
    out=buf.new_empty((n,272))
    try:
        plan.apply(idx,buf[:n],weight,out)
    except RuntimeError:
        _FAILED=True
        print("Q4_PANEL_FAILED",comm.rank,n,"execution",flush=True)
        return original()
    if not verify and n in _READY:
        return out
    ref=original()
    diff=int(torch.count_nonzero(out.view(torch.int16)!=ref.view(torch.int16)))
    if diff:
        _FAILED=True
        print("Q4_PANEL_FAILED",comm.rank,n,diff,flush=True)
    stats=_STATS.setdefault(n,[0,0,0])
    stats[0]+=1
    stats[1]+=out.numel()
    stats[2]+=diff
    if verify:
        if stats[0]<=2 or stats[0]%32==0 or diff:
            print("Q4_PANEL_STATS",comm.rank,n,*stats,flush=True)
    elif not diff:
        _READY.add(n)
        if len(_READY)==len(_ROWS):
            print("Q4_PANEL_READY",comm.rank,len(_READY),flush=True)
    return ref
