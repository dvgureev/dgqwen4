"""Private cuBLASLt plans for the reviewed BF16 matrix shapes."""
import ctypes as C
from pathlib import Path
import torch

_lib=C.CDLL(str(Path(__file__).with_name("libq4lt.so")))
_ptr,_int,_size=C.c_void_p,C.c_int,C.c_size_t
_lib.q4_plan.argtypes=[_int,_int,_int,_int,_size]
_lib.q4_plan.restype=_ptr
_lib.q4_info.argtypes=[_ptr,_int,C.POINTER(_int)]
_lib.q4_info.restype=_int
_lib.q4_mm.argtypes=[_ptr,_int,_ptr,_ptr,_ptr,_ptr,_size,_ptr]
_lib.q4_mm.restype=_int
_lib.q4_release.argtypes=[_ptr]
_lib.q4_release.restype=None


class Plan:
    def __init__(self,n,m,k,ref,scratch):
        assert scratch.dtype==torch.uint8 and scratch.is_contiguous() and scratch.is_cuda
        assert scratch.device.index==torch.cuda.current_device()
        self.scratch=scratch
        self.n,self.m,self.k=n,m,k
        self.stream=torch.cuda.current_stream()
        self.p=_lib.q4_plan(n,m,k,ref,scratch.nbytes)
        if not self.p:
            raise RuntimeError("no cuBLASLt plan")
        self.info=[]
        params=(_int*8)()
        while _lib.q4_info(self.p,len(self.info),params):
            self.info.append(tuple(params))

    def close(self):
        if self.p:
            _lib.q4_release(self.p)
            self.p=None

    def apply(self,i,x,w,out):
        assert self.p and 0<=i<len(self.info)
        assert x.shape==(self.n,self.k) and w.shape==(self.m,self.k) and out.shape==(self.n,self.m)
        assert self.stream==torch.cuda.current_stream()
        assert all(t.device==self.scratch.device and t.is_contiguous() and t.dtype==torch.bfloat16
                   and t.data_ptr()%256==0 for t in (x,w,out))
        code=_lib.q4_mm(self.p,i,x.data_ptr(),w.data_ptr(),out.data_ptr(),
                        self.scratch.data_ptr(),self.scratch.nbytes,self.stream.cuda_stream)
        if code:
            raise RuntimeError(f"cuBLASLt status {code}")
        return out
