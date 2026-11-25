# -*- coding: utf-8 -*-
"""Compare hansu against WebP lossless/lossy on a directory; prints a markdown table."""
import os, sys, time, io
import numpy as np
from PIL import Image
from hansu import codec

def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if m < 1e-9 else 20 * np.log10(255 / np.sqrt(m))

def webp_bytes(img, lossless=True, q=35):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "WEBP", lossless=lossless, quality=q)
    return len(buf.getvalue())

def main(d):
    print("| image | n | hansu B | PSNR | WebP-LL B | WebP q35 B | vs LL | vs q35 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for fn in sorted(os.listdir(d)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")): continue
        im = np.array(Image.open(os.path.join(d, fn)).convert("RGB"))
        t = time.time(); data, rec, route = codec.encode_auto(im, 16, 8, threads=4)
        ms = (time.time() - t) * 1000
        wl = webp_bytes(im, True); w35 = webp_bytes(im, False, 35)
        p = psnr(im, rec[..., :3])
        print(f"| {fn} | {im.shape[0]} | {len(data)} | {p:.2f} | {wl} | {w35} | {len(data)/wl:.2f}x | {len(data)/w35:.2f}x |")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
