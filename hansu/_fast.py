# -*- coding: utf-8 -*-
"""C backend (optional). Built at install time when a compiler is available."""
import ctypes, os
import numpy as np

_lib = None
def _load():
    global _lib
    if _lib is not None: return _lib
    name = "_hs_ac_c.so" if os.name != "nt" else "_hs_ac_c.dll"
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    if not os.path.exists(path):
        raise ImportError("C backend not built; run `python -m hansu.build_c`")
    _lib = ctypes.CDLL(path)
    _lib.hs_encode.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    _lib.hs_encode.restype = ctypes.c_size_t
    _lib.hs_decode.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8)]
    _lib.hs_decode.restype = None
    return _lib

def available():
    try:
        _load(); return True
    except Exception:
        return False

def encode(g, q=1):
    lib = _load()
    g = np.ascontiguousarray(g, np.uint8); h, w = g.shape
    out = (ctypes.c_uint8 * (w * h * 5 + 64))()
    nb = lib.hs_encode(g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h, int(q), out)
    return bytes(out[:nb])

def decode(stream, h, w, q=1):
    lib = _load()
    buf = (ctypes.c_uint8 * len(stream)).from_buffer_copy(stream)
    rec = (ctypes.c_uint8 * (w * h))()
    lib.hs_decode(buf, len(stream), w, h, int(q), rec)
    return np.frombuffer(bytes(rec), np.uint8).reshape(h, w).copy()
