"""SM89 dispatch for the installed vLLM HC up + gate kernel. No weight changes."""
import torch
from vllm.models.qwen4_exp.nvidia.ops.hc import _hc_up_gate_mix_triton_kernel
from vllm.triton_utils import triton


def mix(lowrank, xn, w_up):
    rows = xn.shape[0]
    # Measured for the 2048 hidden features x 4 streams and 256 rank checkpoint.
    if rows <= 32:
        m, warps, stages = 16, 2, 3
    else:
        m, warps, stages = 128, 8, 4
    out = xn.new_empty((rows, 2048))
    grid = (triton.cdiv(rows, m) * 64,)
    _hc_up_gate_mix_triton_kernel[grid](
        lowrank, w_up, xn, out, rows,
        *lowrank.stride(), *w_up.stride(), *xn.stride(),
        2048, 256, 4, m, 128, 32, num_warps=warps, num_stages=stages)
    return out
