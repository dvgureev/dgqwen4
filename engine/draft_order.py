"""Fixed proposal subsets for the pinned tokenizer. No user text or model activations."""
import base64
import hashlib
from pathlib import Path
import re

VOCAB=248320
SHARD=VOCAB//2
MODEL="/model/tiktoken.model"
HASH="8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd"


def order(path=MODEL):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=HASH:
        raise ValueError("unexpected proposal tokenizer")
    priority=[[],[]]
    seen=set()
    for line in data.splitlines():
        raw,idx=line.split()
        i=int(idx)
        assert i not in seen and 0<=i<248044
        seen.add(i)
        b=base64.b64decode(raw,validate=True)
        try:
            s=b.decode()
        except UnicodeDecodeError:
            rank=0
        else:
            if re.search("[А-Яа-яЁё]",s):
                rank=0
            elif s.isascii():
                rank=1
            elif re.match(r"^[\s\W]+$",s):
                rank=2
            else:
                rank=3
        priority[i//SHARD].append((rank,i))
    assert len(seen)==248044
    priority[1].extend((-1,i) for i in range(len(seen),VOCAB))
    return [[i for _,i in sorted(part)] for part in priority]
