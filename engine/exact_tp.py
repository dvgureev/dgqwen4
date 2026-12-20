"""Lossless large-tensor prefill reduction using the two ranks' existing NCCL communicator."""
import ctypes
import os
from pathlib import Path
import torch

_lib = ctypes.CDLL(str(Path(__file__).with_name("libexact.so")))
for fn in (_lib.pack_bf16, _lib.add_bf16):
    fn.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
_lib.bytes_per_group.argtypes = []
_lib.bytes_per_group.restype = ctypes.c_int
_group_bytes = _lib.bytes_per_group()
if _group_bytes not in (188,196,200):
    raise ValueError("unexpected codec width")
_debug = os.getenv("EXACT_STATS") == "1"
_verify = os.getenv("EXACT_VERIFY") == "1"
_counts = [0, 0, 0, 0, 0]


def check(error):
    if error:
        raise RuntimeError(f"exact CUDA error {error}")


def reduce(comm, src):
    # This path must be chosen by both ranks. Group, dtype and tensor count
    # are properties of the collective. Handle layout/alignment locally.
    if (comm.world_size != 2 or src.dtype != torch.bfloat16 or
            not (4*1024**2 <= src.numel() <= 64*1024**2) or src.numel() % 128 or
            torch.cuda.is_current_stream_capturing()):
        return comm.all_reduce(src)
    if src.device != comm.device or src.device.index != torch.cuda.current_device():
        raise ValueError("unexpected TP device")
    stream = torch.cuda.current_stream()
    if not src.is_contiguous() or src.data_ptr() % 8:
        src = src.clone(memory_format=torch.contiguous_format)
    groups = src.numel() // 128
    variable = _group_bytes == 196
    if variable:
        # Only one rank writes to each pair. The existing synchronization for
        # rejection also tells both peers how many exception bytes are needed.
        flags = torch.zeros(4, device=src.device, dtype=torch.int32)
        flag = flags[2*comm.rank:2*comm.rank+2]
    else:
        flag = torch.empty(2, device=src.device, dtype=torch.int32)
    packed = torch.empty(groups*_group_bytes, device=src.device, dtype=torch.uint8)
    check(_lib.pack_bf16(src.data_ptr(), packed.data_ptr(), flag.data_ptr(), groups, stream.cuda_stream))
    # Fall back together on any non-finite value or out-of-range block.
    if variable:
        bad0, tail0, bad1, tail1 = comm.all_reduce(flags, stream=stream).tolist()
        reject = bad0 or bad1 or max(tail0, tail1) > groups*16
        if not reject:
            # Rounded up for NCCL. The entire reserved tail is zeroed in pack_bf16.
            size = (groups*180 + max(tail0,tail1) + 255) & ~255
            packed = packed[:size]
    else:
        reject = comm.all_reduce(flag[:1], stream=stream).item()
    if not reject:
        peer = torch.empty_like(packed)
        comm.group_start()
        try:
            comm.send(packed, 1-comm.rank, stream)
            comm.recv(peer, 1-comm.rank, stream)
        finally:
            comm.group_end()
        out = torch.empty_like(src)
        check(_lib.add_bf16(peer.data_ptr(), src.data_ptr(), out.data_ptr(), groups, stream.cuda_stream))
        if _verify:
            ref = comm.all_reduce(src, stream=stream)
            if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                raise ArithmeticError("BF16 result differs from ncclSum")
    else:
        out = comm.all_reduce(src, stream=stream)
    if _debug and comm.rank == 0:
        _counts[0] += 1
        _counts[1] += int(not reject)
        _counts[2] += src.nbytes
        _counts[3] += src.nbytes if not reject else 0
        _counts[4] += packed.nbytes if not reject else src.nbytes
        if _counts[0] < 6 or not _counts[0] % 81:
            print("EXACT_STAT calls=%d packed=%d bytes=%d saved_path=%d wire=%d" % tuple(_counts),
                  "verified=" + str(_verify), flush=True)
    return out
