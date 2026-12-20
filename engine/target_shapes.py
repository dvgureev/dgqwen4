"""Shape selection shared by the five small decode specializations."""
import os

ROWS=int(os.environ.get("Q4_TARGET_ROWS","4"))
FLEX=os.environ.get("Q4_FLEX","0")
if ROWS not in (4,5) or FLEX not in ("0","1") or (FLEX=="1" and ROWS!=5):
    raise ValueError("unexpected Qwen4 verification shape")
SIZES=(4,5) if FLEX=="1" else (ROWS,)


def features(x):
    return x.ndim==2 and x.shape[0] in SIZES and x.shape[1]==2048
