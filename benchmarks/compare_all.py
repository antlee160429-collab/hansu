# -*- coding: utf-8 -*-
"""Compare hansu against PNG / WebP (lossless and lossy) / JPEG across quality levels.

    python benchmarks/compare_all.py <image-dir> [-o out.csv]

Prints one row per image with bytes and PSNR for every encoder, then a
category summary using a "smallest size reaching the reference PSNR" metric.
"""
import os, sys, io, math, csv, argparse
import numpy as np
from PIL import Image
from hansu import codec

def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if m < 1e-9 else 20 * math.log10(255 / math.sqrt(m))

def enc_pil(img, fmt, **kw):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, fmt, **kw)
    dec = np.array(Image.open(buf).convert("RGB"))
    return len(buf.getvalue()), dec

HANS = [("hansu q1", 1, 1), ("hansu q8", 8, 4), ("hansu q16", 16, 8), ("hansu q32", 32, 16), ("hansu q64", 64, 32)]
PIL_SPECS = [("WebP-LL", "WEBP", dict(lossless=True)),
             ("WebP q35", "WEBP", dict(quality=35)),
             ("WebP q50", "WEBP", dict(quality=50)),
             ("WebP q75", "WEBP", dict(quality=75)),
             ("WebP q90", "WEBP", dict(quality=90)),
             ("PNG", "PNG", dict(optimize=True)),
             ("JPEG q85", "JPEG", dict(quality=85)),
             ("JPEG q95", "JPEG", dict(quality=95))]

def measure(path):
    img = np.array(Image.open(path).convert("RGB"))
    row = {"file": os.path.basename(path), "n": img.shape[0]}
    for name, qy, qc in HANS:
        d, rec, route = codec.encode_auto(img, qy, qc, threads=4)
        row[f"{name} B"] = len(d); row[f"{name} dB"] = round(psnr(img, rec[..., :3]), 2)
        row[f"{name} route"] = route
    for name, fmt, kw in PIL_SPECS:
        try:
            b, dec = enc_pil(img, fmt, **kw)
            row[f"{name} B"] = b; row[f"{name} dB"] = round(psnr(img, dec), 2)
        except Exception as e:
            row[f"{name} B"] = None; row[f"{name} dB"] = None
    return row

ENCODERS = [h[0] for h in HANS] + [p[0] for p in PIL_SPECS]

def smallest_at(row, target_db):
    """Per encoder: smallest byte count among its levels that reach target_db."""
    out = {}
    for name in ENCODERS:
        b = row.get(f"{name} B"); db = row.get(f"{name} dB")
        if b is None or db is None: continue
        if db >= target_db - 1e-9 and (name not in out or b < out[name]):
            out[name] = b
    return out

def main(d, out=None):
    rows = []
    for fn in sorted(os.listdir(d)):
        if fn.lower().endswith((".png", ".jpg", ".jpeg")): rows.append(measure(os.path.join(d, fn)))
    keys = [k for k in rows[0] if k.endswith(" B") or k.endswith(" dB") or k in ("file", "n")]
    w = max(len(k) for k in keys) + 2
    print("".join(k.ljust(w) for k in keys))
    for r in rows: print("".join(str(r[k]).ljust(w) for k in keys))
    if out:
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
        print("->", out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("-o", "--out")
    a = ap.parse_args(); main(a.dir, a.out)
