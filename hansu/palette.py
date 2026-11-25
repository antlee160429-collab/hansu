# -*- coding: utf-8 -*-
"""Indexed-colour mode: K-entry palette + index plane coded by the arithmetic coder."""
import struct
import numpy as np
from . import _backend as AC

MAX_COLORS = 256   # the index plane is uint8, so K must fit in a byte

def to_index(rgb, kmax=MAX_COLORS):
    """RGB -> (palette, index array) or None when too many colours."""
    a = rgb.astype(np.int64)
    keys = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    uk, inv = np.unique(keys.ravel(), return_inverse=True)
    if uk.shape[0] > kmax:
        return None
    pal = np.stack([(uk >> 16) & 255, (uk >> 8) & 255, uk & 255], 1).astype(np.uint8)
    return pal, inv.astype(np.uint8).reshape(rgb.shape[:2])

def pack(pal, idx):
    st = AC.encode(idx, 1)
    return struct.pack("<H", pal.shape[0]) + pal.tobytes() + struct.pack("<I", len(st)) + st

def unpack(payload):
    """payload starts at the K field. Returns (rgb, consumed)."""
    K = struct.unpack("<H", payload[:2])[0]; p = 2
    pal = np.frombuffer(payload[p:p + K * 3], np.uint8).reshape(-1, 3).copy(); p += K * 3
    L = struct.unpack("<I", payload[p:p + 4])[0]; p += 4
    st = payload[p:p + L]
    return pal, st, p + L
