# -*- coding: utf-8 -*-
"""Command line: hansu sign/lib/query/encode/decode/bench/info."""
import argparse, json, os, sys, time
import numpy as np

def _load(p):
    from PIL import Image
    im = np.array(Image.open(p))
    return im if im.ndim == 3 else np.dstack([im, im, im])

def main(argv=None):
    from . import codec, standalone, topology, index, _backend
    ap = argparse.ArgumentParser(prog="hansu", description="HS2 image codec + topology signatures")
    sp = ap.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("sign", help="print or save topology signatures")
    s.add_argument("files", nargs="+"); s.add_argument("-o", "--out-dir")

    s = sp.add_parser("lib", help="build a signature library from a directory")
    s.add_argument("dir"); s.add_argument("-o", "--out", default="hansu-library.json")
    s.add_argument("-r", "--recursive", action="store_true")

    s = sp.add_parser("query", help="find topology neighbours of an image")
    s.add_argument("img"); s.add_argument("--lib", required=True); s.add_argument("-k", type=int, default=3)

    s = sp.add_parser("encode", help="encode an image to .hs2")
    s.add_argument("img"); s.add_argument("-o", "--out", required=True)
    s.add_argument("--qy", type=int, default=16); s.add_argument("--qc", type=int, default=8)
    s.add_argument("--banded", type=int); s.add_argument("--threads", type=int, default=0)

    s = sp.add_parser("decode", help="decode .hs2 (standalone implementation)")
    s.add_argument("inp"); s.add_argument("-o", "--out", required=True)

    s = sp.add_parser("bench", help="encode a directory and report sizes")
    s.add_argument("dir"); s.add_argument("--qy", type=int, default=16); s.add_argument("--qc", type=int, default=8)

    s = sp.add_parser("info", help="show backend and format version")
    a = ap.parse_args(argv)

    if a.cmd == "info":
        from . import _arith, _fast
        print(f"hansu {__import__('hansu').__version__}  format HS2 v{codec.VER}")
        print(f"backend: {_backend.NAME}  (C available: {_fast.available()})")
        return 0

    if a.cmd == "sign":
        for p in a.files:
            sig = topology.signature(_load(p))
            if a.out_dir:
                os.makedirs(a.out_dir, exist_ok=True)
                out = os.path.join(a.out_dir, os.path.splitext(os.path.basename(p))[0] + ".json")
                topology.save(sig, out); print(f"{p} -> {out}")
            else:
                print(json.dumps(sig, ensure_ascii=False, indent=2))
        return 0

    if a.cmd == "lib":
        lib = index.build(a.dir, a.recursive); index.save(lib, a.out)
        print(f"{a.out}: {len(lib)} entries"); return 0

    if a.cmd == "query":
        lib = index.load(a.lib); q = topology.signature(_load(a.img))
        print(f"{a.img}  family={q['family']} colors={q['colors']}")
        for d, p in index.query(lib, q, a.k):
            s = lib[p]
            print(f"  {d:.4f}  {p}  [{s['family']} {s['colors']} colours {s['codec']['bytes']} B]")
        return 0

    if a.cmd == "encode":
        from PIL import Image
        im = _load(a.img); t = time.time()
        if a.banded:
            data = codec.encode_banded(im, a.qy, a.qc, k=a.banded, threads=a.threads or None)
            rec = codec.decode_banded(data)
        else:
            data, rec, route = codec.encode_auto(im, a.qy, a.qc, threads=a.threads or None)
        ms = (time.time() - t) * 1000
        open(a.out, "wb").write(data)
        mse = float(np.mean((im[..., :3].astype(float) - rec[..., :3].astype(float)) ** 2))
        psnr = 99.0 if mse < 1e-9 else 20 * np.log10(255 / np.sqrt(mse))
        print(f"{a.img} -> {a.out}  {len(data)} B  {ms:.0f} ms  PSNR {psnr:.2f} dB")
        return 0

    if a.cmd == "decode":
        from PIL import Image
        rec = standalone.decode(open(a.inp, "rb").read())
        Image.fromarray(rec).save(a.out)
        print(f"{a.inp} -> {a.out}  {rec.shape}")
        return 0

    if a.cmd == "bench":
        tot = 0; rows = []
        for fn in sorted(os.listdir(a.dir)):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")): continue
            p = os.path.join(a.dir, fn); im = _load(p); t = time.time()
            data, rec, route = codec.encode_auto(im, a.qy, a.qc, threads=4)
            rows.append((fn, im.shape, len(data), (time.time() - t) * 1000, route)); tot += len(data)
        print(f"{'file':<28}{'shape':>14}{'bytes':>10}{'ms':>8}  route")
        for r in rows: print(f"{r[0]:<28}{str(r[1]):>14}{r[2]:>10}{r[3]:>8.0f}  {r[4]}")
        print(f"{len(rows)} images, {tot} B total")
        return 0
    return 1
