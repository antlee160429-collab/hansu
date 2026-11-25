# -*- coding: utf-8 -*-
"""Round-trip an image, print the topology signature."""
import sys, numpy as np
from PIL import Image
import hansu

path = sys.argv[1] if len(sys.argv) > 1 else None
if path is None:
    print("usage: python examples/demo.py <image>"); raise SystemExit(1)

img = np.array(Image.open(path).convert("RGB"))
data, rec = hansu.encode(img, qy=16, qc=8)
sig = hansu.signature(img)

mse = float(np.mean((img.astype(float) - rec.astype(float)) ** 2))
psnr = 99.0 if mse < 1e-9 else 20 * np.log10(255 / np.sqrt(mse))

print(f"file        {path}")
print(f"size        {img.shape}")
print(f"hs2 bytes   {len(data)}  ({len(data) * 8 / img.size:.2f} bpp)")
print(f"psnr        {psnr:.2f} dB")
print(f"family      {sig['family']}   colours {sig['colors']}")
print(f"flat/edge   {sig['flat_ratio']} / {sig['edge_density']}")
