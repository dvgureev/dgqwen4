"""Exact top-512 on contiguous index rows, including captured graphs."""
import ctypes
from pathlib import Path
import torch

_lib=None


def load(folder=None):
    global _lib
    if _lib is None:
        target=Path(folder) if folder else Path(__file__).parent
        lib=ctypes.CDLL(str(target/"libqsaexact.so")).select512
        lib.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
        lib.restype=ctypes.c_int
        _lib=lib
        if folder is None:
            print("Q4_QSA_READY",torch.cuda.current_device(),512,flush=True)
    return _lib


def apply(x,lengths,ids,work):
    assert x.ndim==2 and x.stride(1)==1 and x.dtype==torch.float32
    assert 0<x.shape[1]<=524288 and x.shape[1]<=x.stride(0)<2**31
    assert lengths.shape==(x.shape[0],) and lengths.is_contiguous()
    assert ids.shape==(x.shape[0],512) and ids.is_contiguous()
    assert ids.dtype==lengths.dtype==torch.int32
    assert x.is_cuda and ids.device==x.device==lengths.device==work.device
    assert work.dtype==torch.uint8 and work.is_contiguous() and work.numel()>=1048576
    code=load()(x.data_ptr(),lengths.data_ptr(),ids.data_ptr(),x.shape[0],x.shape[1],
                x.stride(0),work.data_ptr(),work.numel(),torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"QSA selector error {code}")
