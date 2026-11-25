# -*- coding: utf-8 -*-
"""HS2 container: versioned header, palette/predictive dual route, banded mode,
alpha plane, CRC32.  Format spec: docs/HS2-format.md"""
import struct, zlib
import numpy as np
from . import _backend as AC
from . import _yco
from . import palette as PAL
from . import tilepal as TP
from . import idx2d as I2D

MAGIC = b"HS2\x00"; VER = 5
F_ALPHA = 1; F_CRC = 4; F_BANDED = 8; F_TILE = 16

def _has_alpha(img):
    return img.shape[2] == 4 and not bool(np.all(img[..., 3] == 255))

def _pred_streams(rgb, qy, qc, reuse=None):
    Y, Cg, Co = _yco.fwd(rgb)
    streams, mns, scs, recs = [], [], [], []
    for i, (ch, q) in enumerate(((Y, qy), (Cg, qc), (Co, qc))):
        mn = int(ch.min()); span = int(ch.max()) - mn
        sc = 1 if span <= 255 else (2 if span <= 510 else 4)
        s = ((ch - mn + sc // 2) // sc).astype(np.uint8)
        st = AC.encode(s, q)
        recs.append(AC.decode(st, *s.shape, q).astype(np.int64) * sc + mn)
        streams.append(st); mns.append(mn); scs.append(sc)
    return streams, mns, scs, _yco.inv(recs[0], recs[1], recs[2])

def encode(img, qy=16, qc=8, use_crc=True, prefer_palette=True):
    """img: HxWx3 or HxWx4 uint8. Returns (bytes, reconstructed array)."""
    img = np.asarray(img, np.uint8)
    h, w = img.shape[:2]
    rgb = np.ascontiguousarray(img[..., :3])
    alpha = _has_alpha(img)
    pal = PAL.to_index(rgb) if prefer_palette else None
    pal_blob = PAL.pack(*pal) if pal else None
    streams, mns, scs, rec_p = _pred_streams(rgb, int(qy), int(qc))
    pred_blob = b"".join(struct.pack("<I", len(s)) + s for s in streams)
    use_pal = pal_blob is not None and len(pal_blob) + 5 < len(pred_blob) + 8
    if use_pal:
        mode = 1
        main = pal_blob
        rec_rgb = pal[0][PAL.unpack(pal_blob)[1].__class__ and np.frombuffer(b"", np.uint8)] if False else None
        K = struct.unpack("<H", pal_blob[:2])[0]
        p = 2 + K * 3
        L = struct.unpack("<I", pal_blob[p:p + 4])[0]
        idx = AC.decode(pal_blob[p + 4:p + 4 + L], h, w, 1)
        rec_rgb = pal[0][idx]
        mns3 = (0, 0, 0); sc3 = bytes([0, 0, 0])
    else:
        mode = 0
        main = pred_blob
        rec_rgb = rec_p
        mns3 = tuple(int(v) for v in mns); sc3 = bytes(scs)
    body = main
    rec_a = None
    if alpha:
        a = np.ascontiguousarray(img[..., 3])
        st = AC.encode(a, 1)
        body = body + struct.pack("<I", len(st)) + st
        rec_a = AC.decode(st, h, w, 1)
    flags = (F_ALPHA if alpha else 0) | (F_CRC if use_crc else 0)
    head = MAGIC + bytes([VER, flags]) + struct.pack("<HHBB", w, h, int(qy), int(qc))
    head += struct.pack("<3h", *mns3) + sc3 + bytes([mode])
    tail = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF) if use_crc else b""
    rec = np.dstack([rec_rgb, rec_a]) if alpha else rec_rgb
    return head + body + tail, rec

def _split_header(data):
    if data[:4] != MAGIC: raise ValueError("not an HS2 stream")
    if data[4] not in (3, 4, 5): raise ValueError("unsupported HS2 version %d" % data[4])
    ver, flags = data[4], data[5]
    w, h, qy, qc = struct.unpack("<HHBB", data[6:12])
    return ver, flags, w, h, qy, qc

def decode(data):
    if data[:4] != MAGIC:
        raise ValueError("not an HS2 stream")
    if data[5] & F_TILE:
        w, h = struct.unpack("<HH", data[6:10])
        return _decode_tiled(data, w, h, data[10], data[11],
                             bool(data[5] & F_ALPHA), bool(data[5] & F_CRC))
    ver, flags, w, h, qy, qc = _split_header(data)
    alpha = bool(flags & F_ALPHA); crc = bool(flags & F_CRC); banded = bool(flags & F_BANDED)
    if banded: return decode_banded(data)
    mode = data[21]
    if mode == 3:
        return _decode_tiled(data, w, h, alpha, crc)
    mns = struct.unpack("<3h", data[12:18]); scs = data[18:21]
    payload = data[22:-4] if crc else data[22:]
    if crc and (zlib.crc32(payload) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    if mode == 1:
        pal, st, _ = PAL.unpack(payload); rgb = pal[AC.decode(st, h, w, 1)]
    else:
        p = 0; sts = []
        for _ in range(3):
            L = struct.unpack("<I", payload[p:p + 4])[0]; p += 4
            sts.append(payload[p:p + L]); p += L
        def ch(i): return AC.decode(sts[i], h, w, [qy, qc, qc][i]).astype(np.int64) * scs[i] + mns[i]
        rgb = _yco.inv(ch(0), ch(1), ch(2))
        p = p
    if alpha:
        L = struct.unpack("<I", payload[p:p + 4])[0]; p += 4
        return np.dstack([rgb, AC.decode(payload[p:p + L], h, w, 1)])
    return rgb

# ---------------- banded ----------------

def _band_blob(sub, asub, qy, qc):
    H, W = sub.shape[:2]
    cands = []
    p = PAL.to_index(sub)
    if p is not None:
        b = struct.pack("<B", 1) + PAL.pack(*p)
        cands.append((len(b), b))
    Y, Cg, Co = _yco.fwd(sub)
    sts, mns, scs = [], [], []
    for ch, q in ((Y, qy), (Cg, qc), (Co, qc)):
        mn = int(ch.min()); span = int(ch.max()) - mn
        sc = 1 if span <= 255 else (2 if span <= 510 else 4)
        s = ((ch - mn + sc // 2) // sc).astype(np.uint8)
        sts.append(AC.encode(s, q)); mns.append(mn); scs.append(sc)
    b = struct.pack("<B", 0) + struct.pack("<3h", *mns) + bytes(scs)
    b += b"".join(struct.pack("<I", len(s)) + s for s in sts)
    cands.append((len(b), b))
    b = min(cands, key=lambda t: t[0])[1]
    if asub is not None:
        st = AC.encode(asub, 1); b = b + struct.pack("<I", len(st)) + st
    return b

def encode_banded(img, qy=16, qc=8, k=4, use_crc=True, threads=None):
    img = np.asarray(img, np.uint8); h, w = img.shape[:2]
    k = max(1, min(k, max(1, h // 8)))
    alpha = _has_alpha(img)
    def one(i):
        y0 = i * (h // k); y1 = (i + 1) * (h // k) if i < k - 1 else h
        sub = np.ascontiguousarray(img[y0:y1, :, :3])
        asub = np.ascontiguousarray(img[y0:y1, :, 3]) if alpha else None
        return _band_blob(sub, asub, int(qy), int(qc))
    if threads:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(threads) as ex: blobs = list(ex.map(one, range(k)))
    else:
        blobs = [one(i) for i in range(k)]
    flags = (F_ALPHA if alpha else 0) | (F_CRC if use_crc else 0) | F_BANDED
    head = MAGIC + bytes([VER, flags]) + struct.pack("<HHBB", w, h, int(qy), int(qc)) + bytes([k])
    body = b"".join(struct.pack("<I", len(b)) + b for b in blobs)
    tail = struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF) if use_crc else b""
    return head + body + tail

def decode_banded(data, band=None):
    ver, flags, w, h, qy, qc = _split_header(data)
    k = data[12]
    alpha = bool(flags & F_ALPHA); crc = bool(flags & F_CRC)
    payload = data[13:-4] if crc else data[13:]
    if crc and (zlib.crc32(payload) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    blobs, p = [], 0
    for _ in range(k):
        L = struct.unpack("<I", payload[p:p + 4])[0]; p += 4
        blobs.append(payload[p:p + L]); p += L
    out = np.zeros((h, w, 4 if alpha else 3), np.uint8)
    bh = h // k
    def one(i):
        b = blobs[i]; y0 = i * bh; y1 = (i + 1) * bh if i < k - 1 else h
        hh = y1 - y0; mode = b[0]; q = 1
        if mode == 1:
            pal, st, _ = PAL.unpack(b[q:]); seg = pal[AC.decode(st, hh, w, 1)]
        else:
            mns = struct.unpack("<3h", b[1:7]); scs = b[7:10]; pp = 10; sts = []
            for _ in range(3):
                L = struct.unpack("<I", b[pp:pp + 4])[0]; pp += 4
                sts.append(b[pp:pp + L]); pp += L
            def ch(j): return AC.decode(sts[j], hh, w, [qy, qc, qc][j]).astype(np.int64) * scs[j] + mns[j]
            seg = _yco.inv(ch(0), ch(1), ch(2)); q = pp
        seg4 = np.zeros((hh, w, 4 if alpha else 3), np.uint8)
        seg4[:, :, :3] = seg
        if alpha:
            L = struct.unpack("<I", b[q:q + 4])[0]; q += 4
            seg4[:, :, 3] = AC.decode(b[q:q + L], hh, w, 1)
        return i, seg4
    if band is not None:
        i, seg = one(band); out[i * bh:i * bh + seg.shape[0]] = seg; return out
    for i in range(k):
        i, seg = one(i); out[i * bh:i * bh + seg.shape[0]] = seg
    return out

TS_LIST = (8, 16, 32, 64, 128)

def _tile_candidates(img, qy, qc, ts_list):
    out = []
    for ts in ts_list:
        if ts > max(np.asarray(img).shape[:2]):
            continue
        r = encode_tiled(img, ts, qy, qc)
        if r is not None:
            out.append(r)
    return out

def encode_auto(img, qy=16, qc=8, threads=4, band_min_bytes=2000, band_min_h=512,
                tile=True, ts_list=TS_LIST):
    """Smallest of whole / banded / tile-palette. Returns (bytes, rec, route)."""
    h, w = np.asarray(img).shape[:2]
    cands = []
    whole, rec = encode(img, qy, qc)
    cands.append((len(whole), whole, rec, "whole"))
    if max(h, w) >= 1024:
        d = encode_banded(img, qy, qc, k=8, threads=threads)
        cands.append((len(d), d, decode_banded(d), "banded k=8"))
    elif h >= band_min_h and len(whole) >= band_min_bytes:
        bd = encode_banded(img, qy, qc, k=4, threads=threads)
        cands.append((len(bd), bd, decode_banded(bd), "banded k=4"))
    if tile:
        for data, rec2, st in _tile_candidates(img, qy, qc, ts_list):
            cands.append((len(data), data, rec2, "tile ts=%d" % st["ts"]))
    best = min(cands, key=lambda t: t[0])
    return best[1], best[2], best[3]

def decode_any(data):
    return decode_banded(data) if (data[5] & F_BANDED) else decode(data)

# ---------------- mode 3: tile-level local palettes ----------------
# header bytes 12..20 reused: ts, ng, reserved
# body: if ng == 1:  u16 K | 3*K RGB (ascending colour key)
#       else:        u16 KG | 3*KG RGB | per group (u16 K | K*u8 global ids)
#       then u32 L + tile-id map stream | u32 L + index-plane stream | [alpha]

def _tile_body(rgb, p, st_t, st_i, idx_mode=0):
    def kof(k):                      # u8 count, 0 == 256
        return struct.pack("<B", k & 0xFF)
    if p["ng"] == 1:
        gl = p["pal_gid"][0]
        out = [kof(gl.size), TP.rgb_of(p["allk"][gl]).tobytes()]
    else:
        out = [struct.pack("<H", p["KG"]), TP.rgb_of(p["allk"]).tobytes()]
        for g in p["pal_gid"]:
            out.append(kof(g.size) + g.astype(np.uint8).tobytes())
    out.append(struct.pack("<B", int(idx_mode)))
    out.append(struct.pack("<H", len(st_t)) + st_t)
    out.append(struct.pack("<I", len(st_i)) + st_i)
    return b"".join(out)

def _tile_stats(p, st_t, st_i, idx_mode=0):
    if p["ng"] == 1:
        side = 1 + 3 * int(p["pal_gid"][0].size); gt = side; gtt = 0
    else:
        gt = 2 + 3 * p["KG"]; gtt = int(sum(1 + g.size for g in p["pal_gid"])); side = gt + gtt
    return {"ts": int(p["ts"]), "ng": int(p["ng"]), "KG": int(p["KG"]),
            "global_table": gt, "group_tables": gtt,
            "tilemap_stream": len(st_t), "index_stream": len(st_i),
            "side_info": side, "header": 12, "n_tiles": int(p["n_tiles"]),
            "mean_pal": float(np.mean([g.size for g in p["pal_gid"]]))
            , "idx_mode": int(idx_mode)}

def _pack_tiled(img, rgb, p, alpha, qy, qc, use_crc, force_idx_mode=None):
    idx = TP.index_plane(rgb, p)
    tid = np.ascontiguousarray(p["tid"].reshape(p["th"], p["tw"]).astype(np.uint8))
    st_t = AC.encode(tid, 1)
    Kmax = int(max((g.size for g in p["pal_gid"]), default=1))
    st_i = AC.encode(idx, 1); idx_mode = 0
    if idx_mode != 1 and I2D.supported(Kmax):
        st2 = I2D.encode(idx, Kmax)
        if len(st2) <= len(st_i):
            st_i, idx_mode = st2, 1
    body = [_tile_body(rgb, p, st_t, st_i, idx_mode)]
    st_a = None
    if alpha:
        st_a = AC.encode(np.ascontiguousarray(img[..., 3]), 1)
        body.append(struct.pack("<I", len(st_a)) + st_a)
    blob = b"".join(body)
    h, w = rgb.shape[:2]
    flags = (F_ALPHA if alpha else 0) | (F_CRC if use_crc else 0) | F_TILE
    head = MAGIC + bytes([VER, flags]) + struct.pack("<HH", w, h) + bytes([int(p["ts"]), int(p["ng"])])
    tail = struct.pack("<I", zlib.crc32(blob) & 0xFFFFFFFF) if use_crc else b""
    rec = TP.rebuild(p["allk"], p["pal_gid"], p["tid"], idx, h, w, int(p["ts"]), p["tw"])
    if alpha:
        rec = np.dstack([rec, AC.decode(st_a, h, w, 1)])
    return head + blob + tail, rec, _tile_stats(p, st_t, st_i, idx_mode)

def encode_tiled(img, ts=32, qy=16, qc=8, use_crc=True, grouping="both"):
    """Lossless tile-palette route. Returns (bytes, rec, stats) or None."""
    img = np.asarray(img, np.uint8)
    rgb = np.ascontiguousarray(img[..., :3])
    alpha = _has_alpha(img)
    plans = []
    if grouping in ("both", "greedy"):
        gp = TP.plan(rgb, ts)
        if gp is not None and gp["ng"] > 1:
            plans.append(gp)
    if grouping in ("both", "single"):
        gp = TP.plan(rgb, ts)
        if gp is not None:
            plans.append(TP.force_single(gp))
    best = None
    for p in plans:
        got = _pack_tiled(img, rgb, p, alpha, qy, qc, use_crc)
        if best is None or len(got[0]) < len(best[0]):
            best = got
    return best

def _decode_tiled(data, w, h, ts, ng, alpha, crc):
    payload = data[12:-4] if crc else data[12:]
    if crc and (zlib.crc32(payload) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    p = 0
    def rd_k(at):
        v = payload[at]; return (256 if v == 0 else v), at + 1
    if ng == 1:
        K, p = rd_k(0)
        allk = TP.keys(np.frombuffer(payload[p:p + 3 * K], np.uint8).reshape(-1, 3).copy())
        p += 3 * K
        pals = [np.arange(K, dtype=np.int64)]
    else:
        KG = struct.unpack("<H", payload[:2])[0]; p = 2
        allk = TP.keys(np.frombuffer(payload[p:p + 3 * KG], np.uint8).reshape(-1, 3).copy())
        p += 3 * KG
        pals = []
        for _ in range(ng):
            K, p = rd_k(p)
            pals.append(np.frombuffer(payload[p:p + K], np.uint8).astype(np.int64)); p += K
    allk = np.ascontiguousarray(np.asarray(allk).astype(np.int64))
    Kmax = int(max((len(g) for g in pals), default=1))
    idx_mode = payload[p]; p += 1
    th, tw = -(-h // ts), -(-w // ts)
    L = struct.unpack("<H", payload[p:p + 2])[0]; p += 2
    tid = AC.decode(payload[p:p + L], th, tw, 1).astype(np.int64).ravel(); p += L
    L = struct.unpack("<I", payload[p:p + 4])[0]; p += 4
    if idx_mode == 1:
        idx = I2D.decode(payload[p:p + L], h, w, Kmax).astype(np.int32)
    else:
        idx = AC.decode(payload[p:p + L], h, w, 1)
    p += L
    rgb = TP.rebuild(allk, pals, tid, idx, h, w, ts, tw)
    if alpha:
        L = struct.unpack("<I", payload[p:p + 4])[0]; p += 4
        return np.dstack([rgb, AC.decode(payload[p:p + L], h, w, 1)])
    return rgb
