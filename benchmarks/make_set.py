# -*- coding: utf-8 -*-
"""Regenerate the two benchmark sets used in README.md.

    python benchmarks/make_set.py [outdir]

Writes `set256/` (10 synthetic graphics) and `set512/` (6 near-real pages).
No external assets are needed; everything is drawn with Pillow.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

N = 256

def _font(sz):
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()

def blocks(colors, nrow=2, ncol=3):
    im = Image.new("RGB", (N, N), colors[0]); d = ImageDraw.Draw(im); k = 0
    for r in range(nrow):
        for c in range(ncol):
            if k < len(colors):
                d.rectangle([c*N//ncol, r*N//nrow, (c+1)*N//ncol, (r+1)*N//nrow], fill=colors[k]); k += 1
    return im

def checker(pal, size=32):
    a = np.zeros((N, N, 3), np.uint8)
    for y in range(0, N, size):
        for x in range(0, N, size):
            a[y:y+size, x:x+size] = pal[((x//size)+(y//size)) % len(pal)]
    return Image.fromarray(a)

def circles(pal):
    im = Image.new("RGB", (N, N), pal[0]); d = ImageDraw.Draw(im)
    for i, c in enumerate(pal[1:], 1):
        d.ellipse([20+i*10, 20+i*10, 120+i*20, 120+i*20], fill=c)
    return im

def ui():
    im = Image.new("RGB", (N, N), (250, 250, 252)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, N, 28], fill=(40, 44, 52))
    for i, c in enumerate([(239, 68, 68), (250, 204, 21), (34, 197, 94)]):
        d.ellipse([8+i*20, 7, 22+i*20, 21], fill=c)
    d.rectangle([16, 48, N-16, 72], fill=(255, 255, 255), outline=(220, 220, 225))
    d.rectangle([16, 88, N-100, 102], fill=(59, 130, 246))
    d.rectangle([16, 112, N-160, 122], fill=(200, 205, 215))
    d.rectangle([16, 132, N-40, 142], fill=(200, 205, 215))
    d.rectangle([16, 168, 110, 200], fill=(59, 130, 246))
    d.rectangle([124, 168, 218, 200], fill=(235, 238, 242))
    return im

def icon(pal):
    im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rectangle([40, 40, 150, 150], fill=pal[0] + (255,))
    d.polygon([(180, 60), (230, 160), (130, 160)], fill=pal[1] + (255,))
    d.ellipse([70, 170, 160, 250], fill=pal[2] + (255,))
    return Image.alpha_composite(Image.new("RGBA", (N, N), (255, 255, 255, 255)), im).convert("RGB")

def gradstep(n=16):
    a = np.zeros((N, N, 3), np.uint8)
    for i in range(n):
        a[:, i*N//n:(i+1)*N//n] = [int(60+i*12), int(90+i*8), int(200-i*9)]
    return Image.fromarray(a)

def stripes(pal, w=8):
    a = np.zeros((N, N, 3), np.uint8)
    for i in range(N//w):
        a[:, i*w:(i+1)*w] = pal[i % len(pal)]
    return Image.fromarray(a)

def noise_k(k=16, seed=7):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, k, (N, N, 3)).astype(np.uint8) * np.uint8(255 // max(k-1, 1))
    return Image.fromarray(a)

def chart():
    im = Image.new("RGB", (N, N), (255, 255, 255)); d = ImageDraw.Draw(im)
    for i, v in enumerate([60, 120, 90, 200, 150, 230]):
        d.rectangle([20+i*38, 240-v, 20+i*38+28, 240], fill=(70+i*30, 120, 200-i*25))
    d.line([20, 240, N-20, 240], fill=(60, 60, 60), width=2)
    return im

P1 = [(18, 18, 24), (232, 120, 60), (60, 110, 190), (126, 200, 140), (245, 245, 245)]
P2 = [(30, 30, 36), (220, 60, 80), (70, 180, 120), (80, 120, 230), (240, 200, 70),
      (160, 90, 200), (230, 230, 235), (120, 120, 130)]

def set256():
    return {
        "blocks2": blocks([(20, 30, 60), (240, 200, 80)]),
        "blocks5": blocks(P1),
        "checker8": checker(P2),
        "circles": circles(P1),
        "ui": ui(),
        "icon": icon([(220, 90, 60), (60, 140, 220), (110, 200, 140)]),
        "gradstep": gradstep(16),
        "stripes4": stripes([(40, 40, 50), (230, 80, 70), (70, 160, 220), (240, 240, 240)]),
        "noise16": noise_k(16),
        "chart": chart(),
    }

M = 512

def shot_ui():
    im = Image.new("RGB", (M, M), (248, 249, 251)); d = ImageDraw.Draw(im)
    d.rectangle([0, 0, M, 56], fill=(32, 36, 44))
    for i, c in enumerate([(232, 76, 61), (245, 196, 70), (46, 190, 110)]):
        d.ellipse([16+i*36, 18, 40+i*36, 42], fill=c)
    d.text((150, 20), "Doubao Office", fill=(240, 240, 245), font=_font(20))
    d.rounded_rectangle([24, 84, M-24, 200], radius=12, fill=(255, 255, 255), outline=(228, 230, 235))
    d.text((44, 100), "Quarterly report", fill=(20, 22, 28), font=_font(22))
    d.text((44, 134), "Revenue grew 18.4% year over year", fill=(90, 96, 108), font=_font(18))
    d.text((44, 162), "Generated 2026-11-25 09:41 CST", fill=(140, 146, 158), font=_font(16))
    for i in range(4):
        y = 232 + i*56
        d.rounded_rectangle([24, y, M-24, y+44], radius=10, fill=(255, 255, 255) if i % 2 else (244, 246, 250))
        d.text((44, y+12), ["Design review", "Sprint planning", "Customer call", "Release notes"][i], fill=(24, 26, 32), font=_font(19))
        d.rounded_rectangle([M-140, y+10, M-44, y+34], radius=8, fill=(59, 130, 246) if i % 2 == 0 else (228, 232, 240))
        d.text((M-124, y+14), "Open" if i % 2 == 0 else "Done", fill=(255, 255, 255) if i % 2 == 0 else (110, 116, 128), font=_font(15))
    return im

def shot_grad():
    y, x = np.mgrid[0:M, 0:M]
    a = np.stack([40 + x//4, 70 + y//4, 190 - (x+y)//8], -1).astype(np.uint8)
    im = Image.fromarray(a); d = ImageDraw.Draw(im)
    d.rounded_rectangle([60, 150, M-60, M-150], radius=28, fill=(252, 252, 254))
    d.text((92, 186), "Hengsu", fill=(30, 34, 44), font=_font(34))
    d.text((92, 236), "parametric image codec", fill=(100, 106, 120), font=_font(18))
    d.rounded_rectangle([92, M-220, 240, M-176], radius=12, fill=(59, 130, 246))
    d.text((126, M-208), "Encode", fill=(255, 255, 255), font=_font(18))
    return im

def shot_text():
    im = Image.new("RGB", (M, M), (255, 255, 255)); d = ImageDraw.Draw(im)
    lines = ["The compression pipeline splits the image into",
             "three YCoCg channels after a reversible colour",
             "transform, predicts each channel with median",
             "edge detection, and codes residuals with an",
             "adaptive binary arithmetic coder driven by",
             "250 context models. Banded mode allows each",
             "strip to be decoded independently.",
             "Quantisation steps are carried in the header",
             "so the decoder reproduces the exact trajectory.",
             "This page exists to stress anti-aliased glyphs."]
    y = 30
    for t in lines * 2:
        d.text((30, y), t, fill=(18, 18, 20), font=_font(20)); y += 26
        if y > M - 30: break
    return im

def shot_icons():
    im = Image.new("RGB", (M, M), (245, 246, 250)); d = ImageDraw.Draw(im)
    cols = [(232, 76, 61), (59, 130, 246), (46, 190, 110), (245, 166, 35),
            (139, 92, 246), (20, 184, 166), (236, 72, 153), (16, 185, 129)]
    for r in range(4):
        for c in range(4):
            cx, cy = 80 + c*112, 80 + r*112
            col = cols[(r*4+c) % len(cols)]
            d.rounded_rectangle([cx-44, cy-44, cx+44, cy+44], radius=18, fill=(255, 255, 255))
            kind = (r*4+c) % 4
            if kind == 0: d.ellipse([cx-22, cy-22, cx+22, cy+22], fill=col)
            elif kind == 1: d.rectangle([cx-22, cy-22, cx+22, cy+22], fill=col)
            elif kind == 2: d.polygon([(cx, cy-24), (cx+24, cy+20), (cx-24, cy+20)], fill=col)
            else: d.rounded_rectangle([cx-26, cy-14, cx+26, cy+14], radius=12, fill=col)
    return im

def shot_chart():
    im = Image.new("RGB", (M, M), (255, 255, 255)); d = ImageDraw.Draw(im)
    for i in range(7):
        x = 60 + i*64
        d.line([x, 40, x, M-60], fill=(238, 240, 245))
    for i in range(6):
        yy = 60 + i*72
        d.line([40, yy, M-40, yy], fill=(238, 240, 245))
    vals = [120, 260, 190, 380, 300, 430]
    for i, v in enumerate(vals):
        x = 60 + i*64
        d.rectangle([x-20, M-60-v, x+20, M-60], fill=(70+i*28, 110, 210-i*20))
    d.line([40, M-60, M-40, M-60], fill=(70, 74, 84), width=2)
    d.line([40, 40, 40, M-60], fill=(70, 74, 84), width=2)
    d.text((60, 16), "Monthly volume (MB)", fill=(60, 64, 74), font=_font(18))
    return im

def shot_photo():
    rng = np.random.default_rng(21)
    base = rng.normal(0, 1, (M, M, 3))
    for _ in range(4):
        base = (base + np.roll(base, 1, 0) + np.roll(base, 1, 1)) / 4
    base = (base - base.min()) / (base.max() - base.min() + 1e-9) * 255
    y, x = np.mgrid[0:M, 0:M]
    tint = np.stack([220 - 40*np.sin(x/90), 200 - 30*np.cos(y/70), 180 + 30*np.sin((x+y)/120)], -1)
    a = np.clip(base * 0.35 + tint * 0.65, 0, 255).astype(np.uint8)
    return Image.fromarray(a)

def set512():
    return {"shot_ui": shot_ui(), "shot_grad": shot_grad(), "shot_text": shot_text(),
            "shot_photo": shot_photo(), "shot_icons": shot_icons(), "shot_chart": shot_chart()}

def main(out="benchmarks/set"):
    for sub, d in (("set256", set256()), ("set512", set512())):
        p = os.path.join(out, sub); os.makedirs(p, exist_ok=True)
        for k, v in d.items(): v.save(os.path.join(p, k + ".png"))
        print(f"{p}: {len(d)} images")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "benchmarks/set")
