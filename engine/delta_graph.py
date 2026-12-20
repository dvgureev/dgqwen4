"""Private CUDA graphs for single-sequence Gated DeltaNet prefill on the reviewed image."""
import os
import torch
from vllm.triton_utils import triton, tl
from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule as fla
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

_VERIFY=os.getenv("Q4_DELTA_VERIFY")=="1"
_LIMIT=int(os.getenv("Q4_DELTA_MAX","512"))
assert _LIMIT in (512,768,1024,1536,2048)
assert FLA_CHUNK_SIZE==64


def height_for(n):
    if n<=512:
        return (n+63)//64*64
    # Limit the total size of private CUDA graph pools. In the reviewed
    # variable-length FLA kernels cu[1] still controls all valid writes.
    return next(h for h in (768,1024,1536,2048) if n<=h)


def original(q,k,v,g,beta,h,cu,indices,offsets,mid=None,cut=None):
    out,last=fla(q=q,k=k,v=v,g=g,beta=beta,initial_state=h,output_final_state=True,
               cu_seqlens=cu,chunk_indices=indices,chunk_offsets=offsets,
               use_qk_l2norm_in_kernel=False,checkpoint_state=mid,checkpoint_offsets=cut)
    return (out,last,mid) if mid is not None else (out,last)


def supported(q,k,v,g,beta,h,cu,indices,offsets):
    # No cross-sequence padding or speculative/decode states.
    if q is None or q.ndim!=4 or not 1<=q.shape[1]<=_LIMIT:
        return False
    if any(x is None or not x.is_cuda or x.device!=q.device for x in
           (q,k,v,g,beta,h,cu,indices,offsets)):
        return False
    n=q.shape[1]
    return (q.shape==k.shape==(1,n,8,128) and v.shape==(1,n,16,128)
            and g.shape==beta.shape==(1,n,16) and h.shape==(1,16,128,128)
            and q.dtype==k.dtype==v.dtype==torch.bfloat16 and g.dtype==beta.dtype==torch.float32
            and h.dtype in (torch.float32,torch.bfloat16) and cu.shape==offsets.shape==(2,)
            and indices.shape==((n+63)//64,2) and cu.dtype==indices.dtype==torch.int32
            and offsets.dtype in (torch.int32,torch.int64)
            and not torch.is_grad_enabled() and not torch.cuda.is_current_stream_capturing())


def bits(a):
    return a.view(torch.int32 if a.element_size()==4 else torch.int16)


@triton.jit(do_not_specialize=["n","height"])
def _stage(Q,K,V,G,B,H,CU,IX,OFF,OQ,OK,OV,OG,OB,OH,OCU,OIX,OOFF,n,height,IX_CAP:tl.constexpr):
    p=tl.program_id(0)
    if p<height:
        i=p*1024+tl.arange(0,1024)
        tl.store(OQ+i,tl.load(Q+i,mask=i<n*1024,other=0))
        tl.store(OK+i,tl.load(K+i,mask=i<n*1024,other=0))
        j=p*2048+tl.arange(0,1024)
        tl.store(OV+j,tl.load(V+j,mask=j<n*2048,other=0))
        tl.store(OV+j+1024,tl.load(V+j+1024,mask=j+1024<n*2048,other=0))
    elif p<height+256:
        i=(p-height)*1024+tl.arange(0,1024)
        tl.store(OH+i,tl.load(H+i))
    elif p==height+256:
        j=tl.arange(0,2)
        tl.store(OCU+j,tl.load(CU+j))
        tl.store(OOFF+j,tl.load(OFF+j))
        k=tl.arange(0,IX_CAP)
        if IX_CAP==16:
            mask=k<height//32
            tl.store(OIX+k,tl.load(IX+k,mask=mask,other=0),mask=mask)
        else:
            # Suffix tiles each belong to the same sequence, beyond cu[1].
            # Never load an index beyond the caller's actual tensor. No
            # two tiles write to the same valid output row.
            valid=k<((n+63)//64)*2
            chunk=tl.where(k%2==0,0,k//2)
            v=tl.load(IX+k,mask=valid,other=0)
            tl.store(OIX+k,tl.where(valid,v,chunk),mask=k<height//32)
    else:
        i=(p-height-257)*1024+tl.arange(0,1024)
        tl.store(OG+i,tl.load(G+i,mask=i<n*16,other=0))
        tl.store(OB+i,tl.load(B+i,mask=i<n*16,other=0))


class Batch:
    def __init__(self, tensors, capture):
        n=tensors[0].shape[1]
        height=height_for(n)
        self.seq=[x.new_zeros((1,height,*x.shape[2:])) for x in tensors[:5]]
        self.meta=[torch.empty_like(x,memory_format=torch.contiguous_format) for x in tensors[5:]]
        if height>512:
            self.meta[2]=tensors[7].new_empty((height//64,2))
        self.height=height
        self.update(tensors)
        # Warm the exact signature on main, then record on a non-default stream.
        # There is no device synchronization while the peer may wait in NCCL.
        for _ in range(2):
            original(*self.seq,*self.meta)
        self.cg=torch.cuda.CUDAGraph()
        with torch.cuda.stream(capture):
            self.cg.capture_begin(capture_error_mode="thread_local")
            try:
                self.saved=original(*self.seq,*self.meta)
            finally:
                self.cg.capture_end()
        self.validated=set()

    def update(self,tensors):
        n=tensors[0].shape[1]
        if len(tensors)==11:
            # One positive, host-validated offset. Never leak a prior export
            # even if a future kernel ignores an offset.
            self.meta[4].zero_()
            self.meta[5].copy_(tensors[10])
        if all(x.is_contiguous() for x in tensors):
            _stage[(self.height+257+self.height//64,)](
                *tensors[:9],*self.seq,*self.meta[:4],n,self.height,16 if self.height<=512 else 64,num_warps=4)
            return
        # Only rows before cu[1] are valid. Explicitly clear any padding
        # rather than making it depend on a preceding request.
        for dst,src in zip(self.seq,tensors[:5]):
            dst[:,:n].copy_(src)
            if n<self.height:
                dst[:,n:].zero_()
        for i,(dst,src) in enumerate(zip(self.meta[:4],tensors[5:9])):
            if i==2 and dst.shape!=src.shape:
                dst[:len(src)].copy_(src)
                dst[len(src):,0].zero_()
                dst[len(src):,1].copy_(torch.arange(len(src),len(dst),dtype=src.dtype,device=src.device))
            else:
                dst.copy_(src)

    def replay(self,n):
        self.cg.replay()
        out,last,*exports=self.saved
        # Return fresh, independent storage, including the recurrent states.
        return (out[:,:n].clone(),last.clone(),*(x.clone() for x in exports))


class Cache:
    def __init__(self,export=False):
        self.export=export
        self.graphs={}
        self.disabled=set()
        self.stream=None
        self.capture=None
        self.stats=[0,0,0,0]+([0] if export else [])
        self.device=None
        self.wide=[0,0,0]

    def run(self,*tensors):
        if len(tensors)!=(11 if self.export else 9) or not supported(*tensors[:9]):
            return None
        q=tensors[0]
        if self.export:
            mid,cut=tensors[9:]
            if not (mid.shape==tensors[5].shape and mid.dtype==tensors[5].dtype
                    and mid.is_contiguous() and mid.device==q.device==cut.device
                    and cut.dtype==torch.int32 and cut.shape==(1,) and cut.is_contiguous()):
                return None
        n=q.shape[1]
        stream=torch.cuda.current_stream(q.device)
        if self.stream is None:
            self.stream=stream
            self.device=q.device
            self.capture=torch.cuda.Stream(device=q.device)
        if self.stream!=stream or self.device!=q.device:
            return None
        key=(height_for(n),tensors[5].dtype,tensors[8].dtype)
        if key in self.disabled:
            return None
        graph=self.graphs.get(key)
        if graph is None:
            if n>512 and torch.cuda.mem_get_info(q.device)[0]<1792*1024**2:
                self.disabled.add(key)
                if _VERIFY:
                    print("Q4_DELTA_RESERVE",q.device.index,n,flush=True)
                return None
            graph=Batch(tensors,self.capture)
            self.graphs[key]=graph
        else:
            graph.update(tensors)
        result=graph.replay(n)
        chunks=(n+63)//64
        if _VERIFY or chunks not in graph.validated:
            ref=original(*tensors)
            diff=[int(torch.count_nonzero(bits(a)!=bits(b))) for a,b in zip(result,ref)]
            self.stats[0]+=1
            self.stats[1]+=sum(t.numel() for t in ref)
            for i,value in enumerate(diff):
                self.stats[2+i]+=value
            if n>512 and _VERIFY:
                self.wide[0]+=1
                self.wide[1]+=sum(t.numel() for t in ref)
                self.wide[2]+=sum(diff)
                if self.wide[0]%30==0 or any(diff):
                    print("Q4_EXPORT_PROOF" if self.export else "Q4_DELTA_PROOF",
                          q.device.index,n,*self.wide,flush=True)
            if any(diff):
                self.disabled.add(key)
            if (_VERIFY and (self.stats[0]<=3 or self.stats[0]%30==0)) or any(diff):
                print("Q4_EXPORT_STAT" if self.export else "Q4_DELTA_STAT",
                      q.device.index,n,len(self.graphs),*self.stats,flush=True)
            graph.validated.add(chunks)
            return ref
        return result


_cache=Cache()
_exports=Cache(export=True)


def run_chunk(fn,use_graph,*,q,k,v,g,beta,initial_state,output_final_state,cu_seqlens,
              chunk_indices,chunk_offsets,use_qk_l2norm_in_kernel,aiter_prefill_metadata):
    if (use_graph and output_final_state and not use_qk_l2norm_in_kernel
            and aiter_prefill_metadata is None):
        out=_cache.run(q,k,v,g,beta,initial_state,cu_seqlens,chunk_indices,chunk_offsets)
        if out is not None:
            return out
    return fn(q=q,k=k,v=v,g=g,beta=beta,initial_state=initial_state,
              output_final_state=output_final_state,cu_seqlens=cu_seqlens,chunk_indices=chunk_indices,
              chunk_offsets=chunk_offsets,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
              aiter_prefill_metadata=aiter_prefill_metadata)



def run_export(fn,allow,offsets,*,q,k,v,g,beta,initial_state,output_final_state,cu_seqlens,
               chunk_indices,chunk_offsets,use_qk_l2norm_in_kernel,checkpoint_state,checkpoint_offsets):
    # The upstream checkpoint builder computed both this host list and its
    # device copy together. The device never needs to synchronize to check it.
    if (allow and output_final_state and not use_qk_l2norm_in_kernel
            and offsets is not None and len(offsets)==1 and 0<offsets[0]<q.shape[1]<=_LIMIT
            and offsets[0]%FLA_CHUNK_SIZE==0 and checkpoint_state is not None
            and checkpoint_offsets is not None):
        out=_exports.run(q,k,v,g,beta,initial_state,cu_seqlens,chunk_indices,chunk_offsets,
                         checkpoint_state,checkpoint_offsets)
        if out is not None:
            rows,final,mid=out
            if mid is not checkpoint_state:
                checkpoint_state.copy_(mid)
            return rows,final
    return fn(q=q,k=k,v=v,g=g,beta=beta,initial_state=initial_state,
              output_final_state=output_final_state,cu_seqlens=cu_seqlens,chunk_indices=chunk_indices,
              chunk_offsets=chunk_offsets,use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
              checkpoint_state=checkpoint_state,checkpoint_offsets=checkpoint_offsets)
