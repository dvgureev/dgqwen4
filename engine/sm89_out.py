"""Ada output projections on the reviewed 40 TP2 decoder layers."""
import torch

from target_shapes import ROWS as _ROWS,SIZES,features
from vllm.model_executor.layers.linear import (
    RowParallelLinear, UnquantizedLinearMethod, cuda_unquantized_gemm)
from small_hc import _proj

_indices=set()


def multiply(x,w):
    out=x.new_empty((x.shape[0],2048))
    # No partial sums or reordered reductions. Each CTA writes eight columns.
    _proj[(256,)](x,w,out,x.shape[0],2048,2048,1,8,128,False,num_warps=1,num_stages=3)
    return out


def eligible(x,w,bias):
    return (bias is None and features(x) and x.dtype==w.dtype==torch.bfloat16
            and w.shape==(2048,2048) and x.is_contiguous() and w.is_contiguous())


def fast(module,x,w,bias):
    if eligible(x,w,bias):
        return multiply(x,w)
    return cuda_unquantized_gemm(module,x,w,bias)


def verify(module,x,w,bias):
    ref=cuda_unquantized_gemm(module,x,w,bias)
    if eligible(x,w,bias):
        from audit_out import checked
        return checked(ref,multiply(x,w),module._q4_index)
    return ref


@torch.inference_mode()
def initialize():
    device=torch.device("cuda",torch.cuda.current_device())
    rng=torch.Generator(device=device).manual_seed(7786)
    w=torch.randn(2048,2048,generator=rng,device=device,dtype=torch.bfloat16)*.015625
    for height in SIZES*3:
        x=torch.randn(height,2048,device=device,dtype=torch.bfloat16,generator=rng)
        a=torch.nn.functional.linear(x,w)
        b=multiply(x,w)
        if not torch.equal(a.view(torch.int16),b.view(torch.int16)):
            raise ArithmeticError("SM89 attention projection mismatch")


def register(proj,index,audit):
    method=proj.quant_method
    if (torch.cuda.get_device_capability()!=(8,9) or type(proj) is not RowParallelLinear or
            not proj.input_is_parallel or proj.tp_size!=2 or proj.reduce_results or proj.bias is not None
            or type(method) is not UnquantizedLinearMethod or method._gemm_impl is not cuda_unquantized_gemm
            or proj.weight.shape!=(2048,2048) or proj.weight.dtype!=torch.bfloat16 or
            not proj.weight.is_contiguous() or index not in range(40) or index in _indices):
        raise RuntimeError(f"unrecognized TP2 output {index}")
    if not _indices:
        initialize()
    _indices.add(index)
    proj._q4_index=index
    method._gemm_impl=verify if audit else fast
    if len(_indices)==40:
        print("Q4_DENSE_READY",torch.cuda.current_device(),40,flush=True)
