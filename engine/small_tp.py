"""Two local GPU workers, one private mailbox per committed decode width."""
import ctypes as C
import mmap
import os
from pathlib import Path
import stat

import torch
import torch.distributed as dist

ROWS=int(os.environ.get("Q4_MAIL_ROWS","6"))
if ROWS not in (6,24):
    raise ValueError("unexpected TP graph limit")
WIDTHS=tuple(2048*m for m in range(1,ROWS+1))
CAPACITY=2048*ROWS//3
BYTES=CAPACITY*8*4
TOTAL=BYTES*len(WIDTHS)
LIB=Path(__file__).with_name("libmailbox.so")
P=C.c_void_p


def check(status):
    if status:
        raise RuntimeError(f"CUDA mailbox status {status}")


def share(group,rank,size=None):
    if size is None:
        size=TOTAL
    if not isinstance(size,int) or not 1<=size<=128*1024*1024:
        raise ValueError("unexpected mapping size")
    # A fresh O_EXCL tmpfs file in the container's own shm namespace. No
    # pickle, public addresses or persistent files. Pin only after unlink.
    nonce=torch.zeros(24,dtype=torch.uint8,device="cpu")
    if not rank:
        nonce.copy_(torch.tensor(list(os.urandom(len(nonce))),dtype=torch.uint8,device="cpu"))
    dist.broadcast(nonce,dist.get_global_rank(group,0),group=group)
    name="/dev/shm/q4-tp-"+bytes(nonce.tolist()).hex()
    fd=None
    try:
        mode=os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC
        if not rank:
            fd=os.open(name,mode|os.O_CREAT|os.O_EXCL,0o600)
            os.ftruncate(fd,size)
        dist.barrier(group=group)
        if rank:
            fd=os.open(name,mode)
        st=os.fstat(fd)
        if not (stat.S_ISREG(st.st_mode) and st.st_uid==os.geteuid()
                and stat.S_IMODE(st.st_mode)==0o600 and st.st_size==size and st.st_nlink==1):
            raise RuntimeError("unexpected TP mailbox")
        data=mmap.mmap(fd,size,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE)
        dist.barrier(group=group)
    finally:
        if fd is not None:
            os.close(fd)
            if not rank:
                os.unlink(name)
    dist.barrier(group=group)
    return data


class Mailbox:
    def __init__(self,comm):
        if (comm is None or comm.disabled or comm.world_size!=2 or comm.rank not in (0,1)
                or not isinstance(comm.group,dist.ProcessGroup) or dist.get_backend(comm.group)!="gloo"
                or torch.cuda.current_device()!=comm.device.index
                or torch.cuda.get_device_capability(comm.device)!=(8,9)
                or torch.cuda.is_current_stream_capturing() or comm._stream_comms):
            raise RuntimeError("expected local TP2, SM89, gloo and primary streams")
        self.lib=C.CDLL(str(LIB))
        if self.lib.mailbox_capacity()!=CAPACITY:
            raise RuntimeError("TP2 workspace capacity mismatch")
        self.lib.mailbox_map.argtypes=[P,C.c_size_t,C.POINTER(P)]
        self.lib.mailbox_unmap.argtypes=[P]
        self.lib.mailbox_sum.argtypes=[P,P,P,P,C.c_int,C.c_int,P]
        self.comm=comm
        self.rank=comm.rank
        self.dev=comm.device
        self.shared=share(comm.group,comm.rank)
        self.ptr=C.addressof(C.c_char.from_buffer(self.shared))
        gpu=P()
        check(self.lib.mailbox_map(self.ptr,TOTAL,C.byref(gpu)))
        self.seq=torch.zeros((len(WIDTHS),CAPACITY),dtype=torch.int32,device=self.dev)
        self.parts={n:(gpu.value+i*BYTES,self.seq.data_ptr()+i*CAPACITY*4)
                    for i,n in enumerate(WIDTHS)}
        torch.cuda.synchronize(self.dev)
        dist.barrier(group=comm.group)
        self.test()
        print("Q4_MAIL_READY",self.rank,len(WIDTHS),flush=True)

    def test(self):
        for n in WIDTHS:
            x=torch.arange(n,device=self.dev,dtype=torch.int32)
            x=(((x*(171+self.rank*44)+self.rank*375)%8191)-4106).bfloat16()
            ref=self.comm.all_reduce(x)
            val=self.launch(x)
            if not torch.equal(ref.view(torch.int16),val.view(torch.int16)):
                raise ArithmeticError("startup BF16 sum mismatch")

    def launch(self,x):
        if x.device!=self.dev or x.dtype!=torch.bfloat16 or torch.cuda.current_device()!=self.dev.index:
            raise RuntimeError("unexpected TP input")
        ptr,seq=self.parts[x.numel()]
        inp=x.contiguous()
        out=torch.empty_like(inp)
        check(self.lib.mailbox_sum(inp.data_ptr(),out.data_ptr(),ptr,seq,x.numel(),self.rank,
                                   torch.cuda.current_stream().cuda_stream))
        return out

    def close(self):
        if self.shared is not None:
            torch.cuda.synchronize(self.dev)
            check(self.lib.mailbox_unmap(self.ptr))
            self.shared.close()
            self.shared=None
            self.parts={}
            self.seq=None
