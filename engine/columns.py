"""Direct SM89 small projections. Keep the order and rounding of cuBLAS splits."""
import ctypes as C
from pathlib import Path
import torch
from target_shapes import ROWS as _ROWS,SIZES,features

CONFIGS=((256,2048,256),(272,8192,272),(512,2048,256))


def load(folder=None,rows=_ROWS):
    f=Path(folder) if folder else Path(__file__).parent
    if rows not in SIZES:
        raise ValueError("expected precompiled output height")
    lib=C.CDLL(str(f/("libcolumns.so" if rows==_ROWS else "libcolumns4.so")))
    if lib.q4_column_rows()!=rows:
        raise RuntimeError("SM89 column binary does not match the batch shape")
    lib.q4_columns.argtypes=[C.c_void_p]*4+[C.c_int,C.c_int,C.c_void_p]
    return lib


def product(lib,x,w,table,kind,index):
    n,k,width=CONFIGS[kind]
    assert x.device==w.device and x.is_cuda and x.device.index==torch.cuda.current_device()
    if x.shape!=(lib.q4_column_rows(),k):
        raise ValueError("column matrix height")
    assert x.shape[0] in SIZES and w.shape==(n,k) and x.is_contiguous() and w.is_contiguous()
    assert x.dtype==w.dtype==torch.bfloat16 and (x.data_ptr()|w.data_ptr())%4==0
    assert 0<=index<=8
    if kind:
        assert table.numel()==65536 and table.is_contiguous() and table.device==w.device
        assert table.dtype==torch.bfloat16
    out=x.new_empty((x.shape[0],width))
    code=lib.q4_columns(x.data_ptr(),w.data_ptr(),out.data_ptr(),table.data_ptr() if kind else None,
                        kind,index,torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"column kernel {code}")
    return out


def activation_table(kind,device):
    if kind==0:
        return None
    if kind==1:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu
        x=torch.arange(-32768,32768,device=device,dtype=torch.int32)
        return hc_silu(x.short().view(torch.bfloat16).reshape(-1,256),4).flatten()
    from shared_branch import tables
    return tables(device)[1]


_lib=None
_layers=set()


@torch.library.custom_op("q4_ada::sm89_columns",mutates_args=())
def selected(x: torch.Tensor,w: torch.Tensor,table: torch.Tensor,kind: int) -> torch.Tensor:
    if _lib is None or kind not in (0,2):
        raise RuntimeError("SM89 column registration missing")
    return product(_lib[x.shape[0]],x,w,table,kind,8)


@selected.register_fake
def _fake(x,w,table,kind):
    return x.new_empty((x.shape[0],256))


@torch.inference_mode()
def initialize(table):
    global _lib
    if torch.cuda.get_device_capability()!=(8,9) or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SM89 columns require eager initialization")
    _lib={height:load(rows=height) for height in SIZES}
    gen=torch.Generator(device=table.device).manual_seed(76552)
    rand=lambda n:torch.randn(n,2048,generator=gen,device=table.device,dtype=torch.bfloat16)
    for k in (0,2):
        for height in SIZES*3:
            x,w=rand(height),rand(CONFIGS[k][0])*.025
            val=torch.nn.functional.linear(x,w)
            if k:
                z=val.new_empty((height,256))
                torch.ops._C.silu_and_mul(z,val)
                val=z
            trial=selected(x,w,table,k)
            if not torch.equal(val.view(torch.int16),trial.view(torch.int16)):
                raise ArithmeticError("SM89 columns validation failed")


def register(block,index,audit,table):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod,cuda_unquantized_gemm
    from vllm.model_executor.layers.fused_moe import GateLinear
    layer=block.gate
    method=layer.quant_method
    if (type(layer) is not GateLinear or type(method) is not UnquantizedLinearMethod
            or method._gemm_impl is not cuda_unquantized_gemm or layer.bias is not None
            or layer.weight.shape!=(256,2048) or layer.weight.dtype!=torch.bfloat16
            or layer.out_dtype not in (None,torch.bfloat16) or not layer.weight.is_contiguous()
            or index not in range(40) or index in _layers):
        raise RuntimeError("unexpected SM89 gate matrix")
    if _lib is None:
        initialize(table)

    def dispatch(module,x,w,bias):
        if not (features(x) and x.dtype==w.dtype==torch.bfloat16 and x.is_contiguous()
                and w.shape==(256,2048) and w.is_contiguous() and bias is None):
            return cuda_unquantized_gemm(module,x,w,bias)
        alt=selected(x,w,table,0)
        if audit:
            from audit_shared import check_route
            return check_route(cuda_unquantized_gemm(module,x,w,bias),alt,index)
        return alt
    method._gemm_impl=dispatch
    _layers.add(index)
    if len(_layers)==40:
        print("Q4_COLUMN_READY",torch.cuda.current_device(),40,8,flush=True)
