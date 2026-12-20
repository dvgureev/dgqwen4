"""Reversible storage for one unquantized BF16 matrix. Never modifies the source."""
import ctypes as C
from pathlib import Path
import torch

P=C.c_void_p
I=C.c_int


def open_lib(folder=None):
    target=Path(folder) if folder else Path(__file__).parent
    lib=C.CDLL(str(target/"libbfpack.so"))
    lib.counts.argtypes=[P,P,P,I,I,P]
    lib.prepare.argtypes=[P,P,P,P,P,P,I,I,I,P]
    lib.apply.argtypes=[P,P,P,P,I,I,I,P]
    lib.apply5.argtypes=lib.apply.argtypes
    return lib


class Storage:
    def __init__(self,lib,w,bias):
        assert w.dtype==torch.bfloat16 and w.is_contiguous() and w.data_ptr()%4==0
        assert w.is_cuda and w.device.index==torch.cuda.current_device()
        assert w.ndim==2 and w.shape[1]==2048
        n=w.shape[0]
        assert 0<n<=124160 and n%64==0 and 0<=bias<=30720
        self.n,self.bias,self.lib=n,bias,lib
        stream=torch.cuda.current_stream().cuda_stream
        count=torch.empty(n//8,device=w.device,dtype=torch.int32)
        flags=torch.empty_like(count)
        code=lib.counts(w.data_ptr(),count.data_ptr(),flags.data_ptr(),n,bias,stream)
        if code:
            raise RuntimeError(f"BF16 count error {code}")
        pref=torch.cumsum(count,0,dtype=torch.int32)
        size=int(pref[-1])
        assert 6*n<=size<=8*n
        self.pack=torch.empty(size*512,device=w.device,dtype=torch.uint8)
        self.meta=torch.empty((n//8,2),device=w.device,dtype=torch.int32)
        errors=torch.zeros(2,dtype=torch.int32,device=w.device)
        code=lib.prepare(w.data_ptr(),pref.data_ptr(),flags.data_ptr(),self.meta.data_ptr(),
                         self.pack.data_ptr(),errors.data_ptr(),n,bias,size,stream)
        if code or errors.tolist()!=[0,0]:
            raise RuntimeError(f"BF16 roundtrip error {code}, {errors.tolist()}")
        self.bytes=self.pack.numel()+self.meta.numel()*4
        self.plain=size-6*n

    def apply(self,x,out,choice):
        m=x.shape[0]
        if m not in (4,5) or x.shape!=(m,2048) or out.shape!=(m,self.n):
            raise ValueError("unexpected rows for packed BF16")
        assert x.device==out.device==self.pack.device
        assert x.dtype==out.dtype==torch.bfloat16
        assert x.is_contiguous() and out.is_contiguous() and x.data_ptr()%4==out.data_ptr()%4==0
        kernel=self.lib.apply if m==4 else self.lib.apply5
        code=kernel(x.data_ptr(),self.pack.data_ptr(),self.meta.data_ptr(),out.data_ptr(),
                            self.n,choice,self.bias,torch.cuda.current_stream().cuda_stream)
        if code:
            raise RuntimeError(f"BF16 packed product error {code}")
        return out
