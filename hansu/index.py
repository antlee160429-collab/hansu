# -*- coding: utf-8 -*-
"""A small signature library: build, save, query by topology distance."""
import json, os
from . import topology

def build(directory, recursive=False):
    from PIL import Image
    lib = {}
    if recursive:
        walk = [(r, fs) for r, _, fs in os.walk(directory)]
    else:
        walk = [(directory, os.listdir(directory))]
    for root, files in walk:
        for fn in sorted(files):
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
                p = os.path.join(root, fn)
                lib[p] = topology.signature(Image.open(p).convert("RGB"))
    return lib

def save(lib, path):
    with open(path, "w") as f: json.dump(lib, f, ensure_ascii=False, indent=2)

def load(path):
    with open(path) as f: return json.load(f)

def query(lib, sig, k=3):
    return sorted(((topology.distance(sig, s), p) for p, s in lib.items()), key=lambda t: t[0])[:k]
