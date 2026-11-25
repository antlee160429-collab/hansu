# -*- coding: utf-8 -*-
"""Pick the C backend when built, else the pure-Python reference implementation."""
from . import _arith

try:
    from . import _fast
    if _fast.available():
        encode = _fast.encode
        decode = _fast.decode
        NAME = "c"
    else:
        raise ImportError
except Exception:
    encode = _arith.encode
    decode = _arith.decode
    NAME = "py"
