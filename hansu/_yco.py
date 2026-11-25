# -*- coding: utf-8 -*-
"""Reversible YCoCg-R colour transform (integer, exact)."""
import numpy as np

def fwd(rgb):
    R = rgb[..., 0].astype(np.int32); G = rgb[..., 1].astype(np.int32); B = rgb[..., 2].astype(np.int32)
    Co = R - B; t = B + (Co >> 1); Cg = G - t; Y = t + (Cg >> 1)
    return Y.astype(np.int64), Cg.astype(np.int64), Co.astype(np.int64)

def inv(Y, Cg, Co):
    t = Y - (Cg >> 1); G = Cg + t; B = t - (Co >> 1); R = B + Co
    return np.clip(np.stack([R, G, B], -1), 0, 255).astype(np.uint8)
