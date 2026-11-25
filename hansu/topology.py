# -*- coding: utf-8 -*-
"""Topology signature: a compact structural description of an image.

The signature describes *structure*, not content: colour count, flatness,
edge density, dominant periods, entropy, plus the codec's own result.  It is
the hook that lets other systems (search, routing, generation) talk to this
codec without understanding the bitstream.
"""
import json
import numpy as np
from . import codec

def _period(profile, lo=4, hi=64, thr=0.5):
    p = profile - profile.mean()
    if p.std() < 3.0: return 0
    ac = np.correlate(p, p, "full")[len(p)-1:]
    ac /= (ac[0] + 1e-9)
    best = 0; bestv = 0.0
    for i in range(max(lo, 1), min(hi, ac.size - 1)):
        if ac[i] >= ac[i-1] and ac[i] >= ac[i+1] and ac[i] > thr and ac[i] > bestv:
            best = i; bestv = float(ac[i])
    return best

def family_of(flat, K, px, py, ent):
    if flat > 0.97 and K <= 16: return "flat-blocks"
    if px or py:
        if px and py and abs(px - py) <= 1: return "checker"
        return "stripes-x" if px else "stripes-y"
    if flat > 0.85 and K <= 64: return "sparse-graphic"
    if flat > 0.6: return "ui-like"
    if ent < 4.5: return "gradient-lowrelief"
    return "photographic"

def signature(img, probe=True):
    img = np.asarray(img, np.uint8)
    rgb = img[..., :3]; h, w = rgb.shape[:2]
    a = rgb.astype(np.int64)
    keys = (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]
    uk, cnt = np.unique(keys.ravel(), return_counts=True)
    K = int(uk.shape[0])
    pal = np.stack([(uk >> 16) & 255, (uk >> 8) & 255, uk & 255], 1).astype(np.uint8)
    top = pal[np.argsort(-cnt)[:min(16, K)]].tolist()
    flat = float(((keys[:, 1:] == keys[:, :-1]).mean() + (keys[1:, :] == keys[:-1, :]).mean()) / 2)
    gray = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    edge = float((((np.abs(np.diff(gray, axis=1)) > 16).mean() + (np.abs(np.diff(gray, axis=0)) > 16).mean()) / 2))
    px, py = _period(gray.mean(0)), _period(gray.mean(1))
    hist = np.bincount(np.clip(gray.astype(np.uint8).ravel(), 0, 255), minlength=256).astype(float)
    p = hist / hist.sum(); p = p[p > 0]
    ent = float(-(p * np.log2(p)).sum())
    sig = {
        "size": [h, w], "colors": K, "palette_top16": top,
        "flat_ratio": round(flat, 4), "edge_density": round(edge, 4),
        "period_x": int(px), "period_y": int(py), "gray_entropy": round(ent, 3),
        "family": family_of(flat, K, px, py, ent),
    }
    if probe:
        data, rec, route = codec.encode_auto(rgb, 16, 8, threads=1)
        mse = float(np.mean((rgb.astype(float) - rec.astype(float)) ** 2))
        psnr = 99.0 if mse < 1e-9 else float(20 * np.log10(255 / np.sqrt(mse)))
        sig["codec"] = {"bytes": len(data), "psnr": round(psnr, 2), "route": route, "version": codec.VER}
    return sig

def vector(sig):
    return np.array([np.log2(max(sig["colors"], 1)) / 16.0, sig["flat_ratio"],
                     sig["edge_density"], 1.0 if sig["period_x"] or sig["period_y"] else 0.0,
                     sig["gray_entropy"] / 8.0], np.float32)

def distance(a, b, w=(1.0, 1.2, 1.0, 0.8, 1.0)):
    d = (vector(a) - vector(b)) * np.array(w, np.float32)
    return float(np.sqrt((d * d).sum()))

def save(sig, path):
    with open(path, "w") as f: json.dump(sig, f, ensure_ascii=False, indent=2)
