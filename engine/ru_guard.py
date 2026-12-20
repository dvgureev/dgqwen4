"""Add an independent CJK-only gate to the checkpoint's V2 ScriptGuard."""
from script_guard import ScriptGuard, MODES
from ru_policy import cjk_bytes, policy, user_text, language_hints, has_tool_result


class RuGuard(ScriptGuard):
    def __init__(self, vllm_config, req_states):
        import torch
        from script_guard_vocab import find_vocab_file, read_vocab
        super().__init__(vllm_config, req_states)
        self.vocab = dict(read_vocab(find_vocab_file(vllm_config.model_config.model)))
        assert self.vocab[846] == b"user" and self.vocab[198] == b"\n"
        ids = sorted(t for t, raw in self.vocab.items() if t < self.V and cjk_bytes(raw))
        if not 20000 <= len(ids) < self.V:
            raise ValueError("unexpected Qwen4 CJK token count")
        self.hints = language_hints(self.vocab, self.V, ids)
        self.suppress = torch.zeros_like(self.on)
        self.cjk_ids = torch.tensor(ids, device=self.device, dtype=torch.int32)
        self.active = self.maybe.copy()
        self.distinguish = self.maybe.copy()

    def apply_staged_writes(self):
        if not self.pending:
            return
        ids = self.req_states.all_token_ids.gpu
        for slot, (mode, _, _) in list(self.pending.items()):
            flag = 0
            if mode != MODES["off"]:
                length = int(self.req_states.prompt_len.np[slot])
                prompt = ids[slot, :length].cpu().numpy()
                text = user_text(prompt, self.vocab, self.hints)
                flag = policy(text)
                if mode == MODES["ru"]:
                    flag = 1
                elif flag == 1 and has_tool_result(prompt):
                    # A tool may return identifiers absent from a Russian task.
                    # Exempt only seen vocabulary inside a generated tool call.
                    import numpy as np
                    if (np.take(self.hints,prompt,mode='clip')&2).any():
                        flag=3
                elif flag < 0:
                    self.pending[slot] = (MODES["off"], 0., 0.)
                    self.maybe[slot] = False
            self.distinguish[slot] = flag == 3
            self.active[slot] = flag > 0
            self.suppress[slot] = max(flag, 0)
        super().apply_staged_writes()

    def apply(self, logits, ctx):
        logits = super().apply(logits, ctx)
        if self.active[ctx.idx_mapping_np].any():
            from ru_kernel import suppress_cjk,arguments
            special=bool(self.distinguish[ctx.idx_mapping_np].any())
            modes=arguments(ctx,self.req_states,self.suppress) if special else self.suppress
            suppress_cjk(logits, ctx.expanded_idx_mapping, modes, self.cjk_ids,
                         self.grp, self.exempt,special)
        return logits
