# -*- coding: utf-8 -*-
"""hansu — a structural image codec with topology signatures.

    from hansu import encode, decode
    data, rec = encode(img)          # img: HxWx3 or HxWx4 uint8
    img2 = decode(data)

Format: HS2 v5 (docs/HS2-format.md).  Pure-Python reference coder included;
optional C backend via `python -m hansu.build_c`.
"""
__version__ = "0.3.0"

from .codec import encode, decode, encode_banded, decode_banded, encode_auto, decode_any
from .topology import signature, distance
from .standalone import decode as decode_reference
from . import _backend as _b

BACKEND = _b.NAME
