"""Prepare QKVZ rows during the previous feed-forward TP exchange.

The object belongs to a single layer call. Nothing containing request
data is retained after the following attention operation.
"""
import torch

import gdn_mirror
import expert_overlap

_READY = set()
_DISABLED = False
_STATS = [0,0,0,0,0]
_SLICES = ((0,1920),(1920,3456),(3456,4992),(4992,6528))


def prepare(layer,item,mode):
    if (torch.compiler.is_compiling() or not isinstance(item,expert_overlap.Pending)
            or _DISABLED or item.block not in expert_overlap._CHECKED
            or gdn_mirror._ENABLED is not True or layer not in gdn_mirror._CHECKED
            or gdn_mirror.eligible(layer,item.x,item.index+1) is None):
        return None
    return Projections(layer,mode)


class Projections:
    def __init__(self,layer,mode):
        assert mode in ("local","both","verify")
        self.layer,self.mode = layer,mode
        self.local = layer.in_proj_qkvz.weight.new_empty((6528,6144))
        self.peer = self.local.new_empty((3968,6144)) if mode!="local" else None
        self.cursor = 0

    def panel(self,x,sl):
        assert self.cursor < 4 and (sl.start,sl.stop)==_SLICES[self.cursor]
        assert x.shape==(6528,2048) and x.is_contiguous()
        # Fixed row counts give the same K reduction order on this image.
        # The narrow BA projection must always retain all 6528 input rows.
        torch.mm(x[sl],self.layer.in_proj_qkvz.weight.t(),out=self.local[sl])
        if self.peer is not None and sl.start<3968:
            part = slice(sl.start,min(sl.stop,3968))
            torch.mm(x[part],gdn_mirror._BANK[self.layer].qkvz.t(),out=self.peer[part])
        self.cursor+=1

    def finish(self,layer,x,comm):
        global _DISABLED
        if self.cursor==0:
            # Variable packing could not fit. The TP sum was done in one call.
            return None,None
        assert layer is self.layer and self.cursor==4 and not _DISABLED
        if self.mode!="verify" and layer in _READY:
            return self.local,self.peer
        refs = [(layer.in_proj_qkvz(x)[0],self.local)]
        if self.peer is not None:
            refs.append((torch.nn.functional.linear(x[:3968],gdn_mirror._BANK[layer].qkvz),self.peer))
        # Checking in small chunks avoids a second full-width int64 temporary.
        diffs = torch.stack([sum(torch.count_nonzero(a.view(torch.int16)!=b.view(torch.int16))
                                 for a,b in zip(u.split(512),v.split(512),strict=True))
                             for u,v in refs]).to(torch.int32)
        if self.mode=="verify":
            diff=diffs.tolist()
            _STATS[0]+=1
            _STATS[1]+=self.local.numel()
            _STATS[2]+=self.peer.numel()
            _STATS[3]+=diff[0]
            _STATS[4]+=diff[1]
            if _STATS[0]<=2 or _STATS[0]%28==0:
                print("Q4_AHEAD_STATS",comm.rank,*_STATS,flush=True)
        else:
            count = comm.all_reduce(diffs,stream=torch.cuda.current_stream()).tolist()
            if any(count):
                print("Q4_AHEAD_FAILED",comm.rank,*count,flush=True)
                _DISABLED=True
            else:
                _READY.add(layer)
                if len(_READY)==28:
                    print("Q4_AHEAD_READY",comm.rank,len(_READY),self.mode,flush=True)
        return None,None
