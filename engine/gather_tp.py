"""Exact last-axis joins on two local SM89 workers, with an optional score codec."""
import ctypes as C
from pathlib import Path
import torch
import torch.distributed as dist
import small_tp as tp
from small_tp import P,check

KEYS=((1,1024),(4,1024),(5,1024),(16,1024),(20,1024),(1,2368),(4,124160),(5,124160))
LIB=Path("/out/libgather.so")


def capacity(m,w):
    return (((m*w+2)//3)+15)&~15


def nccl(c,x):
    size=x.size()
    out=torch.empty((size[0]*2,)+size[1:],dtype=x.dtype,device=x.device)
    c.all_gather(out,x.contiguous())
    return out.reshape((2,)+size).movedim(0,x.ndim-1).reshape(size[:-1]+(2*size[-1],))


class Join:
    def __init__(self,c,packed=False):
        assert c.world_size==2 and c.rank in (0,1)
        assert not c.disabled and not c._stream_comms and torch.cuda.get_device_capability(c.device)==(8,9)
        assert isinstance(c.group,dist.ProcessGroup) and dist.get_backend(c.group)=="gloo"
        if torch.cuda.current_device()!=c.device.index or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("expected primary TP2 device during initialization")
        self.scores=None
        if packed:
            self.scores=C.CDLL(str(Path(__file__).with_name("libscore_join.so")))
            self.scores.join_scores.argtypes=[P,P,P,P,C.c_int,C.c_int,C.c_int,P]
        self.lib=C.CDLL(str(Path(__file__).with_name("libgather.so") if packed else LIB))
        self.lib.mailbox_map.argtypes=[P,C.c_size_t,C.POINTER(P)]
        self.lib.mailbox_unmap.argtypes=[P]
        self.lib.join_launch.argtypes=[P,P,P,P,C.c_int,C.c_int,C.c_int,P]
        self.comm=c
        self.rank=c.rank
        self.dev=c.device
        # Separate, disjoint mapped pages for each width. For the packed
        # vocabulary messages each four words need eight 64-bit slots, plus
        # three device counters (one base and one per escape parity).
        widths=[]
        for m,w in KEYS:
            widths.append((m*w//4*64,m*w//4*3) if packed and w==124160 else
                          (capacity(m,w)*32,capacity(m,w)))
        size=sum(z[0] for z in widths)
        count=sum(z[1] for z in widths)
        self.shared=tp.share(c.group,c.rank,size)
        self.ptr=C.addressof(C.c_char.from_buffer(self.shared))
        gpu=P()
        check(self.lib.mailbox_map(self.ptr,size,C.byref(gpu)))
        self.seq=torch.zeros(count,dtype=torch.int32,device=self.dev)
        self.parts={}
        at=offset=0
        for k,(length,n) in zip(KEYS,widths,strict=True):
            self.parts[k]=(gpu.value+offset,self.seq.data_ptr()+at*4)
            offset+=length
            at+=n
        assert at==count and offset==size
        torch.cuda.synchronize(self.dev)
        dist.barrier(group=c.group)

        if packed:
            self.test()
            print("Q4_JOIN_READY",self.rank,len(KEYS),7,flush=True)

    @staticmethod
    def key(x):
        if x.ndim not in (2,3) or x.numel()==0:
            return None
        if x.dtype==torch.bfloat16 and x.shape[-1] in (1024,124160):
            return x.numel()//x.shape[-1],x.shape[-1]
        if x.dtype==torch.int32 and x.shape==(1,1184):
            return (1,2368)
        return None

    def test(self):
        for m,w in KEYS:
            raw=torch.arange(m*w,device=self.dev,dtype=torch.int32)
            x=((raw*(171+10*self.rank)+5+self.rank*375)&65535).to(torch.int16)
            x=x.view(torch.int32).reshape(1,-1) if w==2368 else x.view(torch.bfloat16).reshape(m,w)
            for _ in range(2):
                got=self.launch(x)
                ref=nccl(self.comm,x)
                if not torch.equal(ref.view(torch.int16),got.view(torch.int16)):
                    raise ArithmeticError("startup TP2 join mismatch")

    def launch(self,x):
        if (x.ndim<2 or x.device!=self.dev or x.dtype not in (torch.int32,torch.bfloat16)
                or torch.cuda.current_device()!=self.dev.index):
            raise RuntimeError("unexpected TP input")
        m=x.numel()//x.shape[-1]
        w=x.shape[-1]*(x.element_size()//2)
        ptr,seq=self.parts[m,w]
        t=x.contiguous()
        out=x.new_empty((*x.shape[:-1],2*x.shape[-1]))
        stream=torch.cuda.current_stream().cuda_stream
        if self.scores is not None and w==124160:
            if t.data_ptr()%8:
                t=t.clone()
            check(self.scores.join_scores(t.data_ptr(),out.data_ptr(),ptr,seq,m,self.rank,7,stream))
        else:
            check(self.lib.join_launch(t.data_ptr(),out.data_ptr(),ptr,seq,m,w,self.rank,stream))
        return out

    def close(self):
        if self.shared is not None:
            torch.cuda.synchronize(self.dev)
            check(self.lib.mailbox_unmap(self.ptr))
            self.shared.close()
            self.shared=None
            self.parts={}
            self.seq=None
