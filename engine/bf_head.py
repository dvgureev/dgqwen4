"""Private, reversible BF16 target-head cache for the immutable release."""
import torch

from target_shapes import ROWS as _ROWS,SIZES,features
from bf_pack import Storage,open_lib


@torch.inference_mode()
def prepare(target,language,head,choice,audit,part=None):
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm import envs
    owner=language if getattr(language,"lm_head",None) is head else target
    proc=owner.logits_processor
    w=head.weight
    if (getattr(owner,"lm_head",None) is not head or type(head) is not ParallelLMHead or
            head.tp_size!=2 or head.tp_rank not in (0,1) or type(proc) is not LogitsProcessor or
            proc.org_vocab_size!=248320 or proc.head_dtype not in (None,torch.bfloat16)
            or w.shape!=(124160,2048) or w.dtype!=torch.bfloat16 or not w.is_contiguous()
            or torch.cuda.get_device_capability()!=(8,9) or envs.VLLM_BATCH_INVARIANT
            or torch.cuda.is_current_stream_capturing() or choice not in range(12)
            or "_apply_head" in vars(proc)):
        raise RuntimeError("expected original SM89 TP2 target head")
    native=proc._apply_head
    ptr=w.data_ptr()
    storage=Storage(open_lib(),w,13795)
    n=124160
    if not 380000000<storage.bytes<420000000:
        raise RuntimeError("unexpected BF16 head length")
    rng=torch.Generator(device=w.device).manual_seed(778961)
    for height in SIZES*5:
        x=torch.randn(height,2048,device=w.device,dtype=w.dtype,generator=rng)
        ref=native(head,x,None)
        alt=storage.apply(x,torch.empty_like(ref),choice)
        if not torch.equal(ref.view(torch.int16),alt.view(torch.int16)):
            raise ArithmeticError("BF16 head product mismatch")

    def project(lm_head,hidden_states,embedding_bias):
        x=hidden_states
        if not (lm_head is head and embedding_bias is None and features(x)
                and head.weight is w and w.data_ptr()==ptr and x.dtype==torch.bfloat16
                and x.device==w.device and x.is_contiguous() and not x.data_ptr()%4):
            return native(lm_head,x,embedding_bias)
        alt=storage.apply(x,torch.empty((x.shape[0],n),device=x.device,dtype=x.dtype),choice)
        if audit:
            from audit_head import checked
            ref=native(lm_head,x,embedding_bias)
            checked(ref,alt)
            return ref
        return alt

    if part is not None:
        assert _ROWS==4
        from head_stream import install
        install(proc,head,storage,choice,part,audit)
    else:
        proc._apply_head=project
    print("Q4_BF_READY",head.tp_rank,choice,n,storage.bytes,flush=True)
