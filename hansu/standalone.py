# -*- coding: utf-8 -*-
"""Standalone HS2 decoder — written only from docs/HS2-format.md.

It does not import ``codec``, ``_arith`` or ``_backend``.  Two independent
implementations agreeing bit-for-bit is the evidence that the format is
unambiguous; run ``pytest`` to check that on every test image.
"""
import struct, zlib
import numpy as np

MAGIC = b"HS2\x00"
NB = 32

class BitReader:
    __slots__ = ("d", "p", "n")
    def __init__(self, data):
        self.d = data; self.p = 0; self.n = len(data) * 8
    def bit(self):
        if self.p >= self.n: return 0
        v = (self.d[self.p >> 3] >> (7 - (self.p & 7))) & 1
        self.p += 1
        return v

class AE:
    __slots__ = ("br", "low", "high", "value")
    def __init__(self, br):
        self.br = br
        self.low = 0; self.high = 0xFFFFFFFF; self.value = 0
        for _ in range(32):
            self.value = ((self.value << 1) | br.bit()) & 0xFFFFFFFF
    def bit(self, p0):
        rng = self.high - self.low + 1
        bound = (rng * p0) >> 12
        if bound < 1: bound = 1
        if bound >= rng: bound = rng - 1
        if self.value < self.low + bound:
            self.high = self.low + bound - 1; b = 0
        else:
            self.low = self.low + bound; b = 1
        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000; self.high -= 0x80000000; self.value -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000; self.high -= 0x40000000; self.value -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.value = ((self.value << 1) & 0xFFFFFFFF) | self.br.bit()
        return b

def q5(v):
    if v < -6: return -2
    if v < -2: return -1
    if v <= 2: return 0
    if v <= 6: return 1
    return 2

def ctx_of(rec, w, y, x):
    if y == 0 or x == 0: return 0
    d1 = int(rec[(y-1)*w+x]) - int(rec[(y-1)*w+x-1])
    d2 = int(rec[(y-1)*w+x-1]) - int(rec[y*w+x-1])
    d3 = int(rec[y*w+x-1]) - int(rec[(y-1)*w+x])
    act = 1 if (abs(d1)+abs(d2)+abs(d3)) > 8 else 0
    return (((q5(d1)+2)*5 + (q5(d2)+2))*5 + (q5(d3)+2))*2 + act

def predict(rec, w, y, x):
    if y == 0:
        return int(rec[x-1]) if x > 0 else 128
    if x == 0:
        return int(rec[(y-1)*w])
    a = int(rec[y*w+x-1]); b = int(rec[(y-1)*w+x]); c = int(rec[(y-1)*w+x-1])
    if c >= max(a, b): return min(a, b)
    if c <= min(a, b): return max(a, b)
    return a + b - c

def dec_block(stream, w, h, q):
    br = BitReader(stream); ae = AE(br)
    N0 = np.ones(250*NB, np.int64); N1 = np.ones(250*NB, np.int64)
    rec = np.zeros(w*h, np.int64)
    for y in range(h):
        for x in range(w):
            base = ctx_of(rec, w, y, x) * NB
            kk = None
            for i in range(13):
                idx = base + (i if i < 12 else 12)
                p0 = max(1, min(4095, int((N0[idx] << 12) // (N0[idx] + N1[idx]))))
                if ae.bit(p0) == 0:
                    N0[idx] += 1; kk = i; break
                N1[idx] += 1
            if kk is None: kk = 13
            mag = 0
            if kk > 1:
                for i in range(kk-2, -1, -1):
                    idx = base + 18 + (i if i < 7 else 7)
                    p0 = max(1, min(4095, int((N0[idx] << 12) // (N0[idx] + N1[idx]))))
                    bt = ae.bit(p0); mag = (mag << 1) | bt
                    if bt == 0: N0[idx] += 1
                    else: N1[idx] += 1
                mag |= (1 << (kk-1))
            elif kk == 1:
                mag = 1
            rq = mag
            if kk > 0:
                idx = base + 26
                p0 = max(1, min(4095, int((N0[idx] << 12) // (N0[idx] + N1[idx]))))
                bt = ae.bit(p0)
                if bt == 0: N0[idx] += 1
                else: N1[idx] += 1
                if bt: rq = -rq
            rec[y*w+x] = max(0, min(255, predict(rec, w, y, x) + rq * q))
    return rec.reshape(h, w).astype(np.int64)

def inv_ycocg(Y, Cg, Co):
    t = Y - (Cg >> 1); G = Cg + t; B = t - (Co >> 1); R = Co + B
    return np.stack([R, G, B], -1)

def header(data):
    assert data[:4] == MAGIC, "magic"
    ver, flags = data[4], data[5]
    w, h, qy, qc = struct.unpack("<HHBB", data[6:12])
    return ver, flags, w, h, qy, qc, bool(flags & 1), bool(flags & 4), bool(flags & 8)

def dec_block2d(stream, w, h, K):
    """Index plane with the 2-D neighbourhood context (format §4c)."""
    br = BitReader(stream); ae = AE(br)
    nb = (K + 1) * (K + 1)
    N0 = np.ones(nb * NB, np.int64); N1 = np.ones(nb * NB, np.int64)
    rec = np.zeros(w * h, np.int64)
    for y in range(h):
        for x in range(w):
            o = y * w + x
            L = int(rec[o - 1]) if x > 0 else K
            T = int(rec[o - w]) if y > 0 else K
            TL = int(rec[o - w - 1]) if (x > 0 and y > 0) else K
            base = (L * (K + 1) + T) * NB
            if L == K:
                pred = 0 if T == K else T
            elif T == K:
                pred = L
            else:
                pred = min(L, T) if TL >= max(L, T) else (max(L, T) if TL <= min(L, T) else L + T - TL)
            kk = 0
            while True:
                idx = base + (kk if kk < 12 else 12)
                p0 = max(1, min(4095, int((N0[idx] << 12) // (N0[idx] + N1[idx]))))
                if ae.bit(p0) == 0:
                    N0[idx] += 1; break
                N1[idx] += 1; kk += 1
                if kk > 12: break
            mag = 0
            if kk > 1:
                for i in range(kk - 2, -1, -1):
                    idx = base + 18 + (i if i < 7 else 7)
                    p0 = max(1, min(4095, int((N0[idx] << 12) // (N0[idx] + N1[idx]))))
                    bt = ae.bit(p0); mag = (mag << 1) | bt
                    if bt == 0: N0[idx] += 1
                    else: N1[idx] += 1
                mag |= (1 << (kk - 1))
            elif kk == 1:
                mag = 1
            rq = mag
            if kk > 0:
                idx = base + 26
                p0 = max(1, min(4095, int((N0[idx] << 12) // (N0[idx] + N1[idx]))))
                bt = ae.bit(p0)
                if bt == 0: N0[idx] += 1
                else: N1[idx] += 1
                if bt: rq = -rq
            rec[o] = pred + rq
    return rec.reshape(h, w).astype(np.uint8)

def _tile_decode(data, w, h, ts, ng, has_alpha, has_crc):
    body = data[12:-4] if has_crc else data[12:]
    if has_crc and (zlib.crc32(body) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    th, tw = -(-h // ts), -(-w // ts)
    p = 0
    if ng == 1:
        K = body[0] or 256; p = 1
        gpal = np.frombuffer(body[p:p + 3 * K], np.uint8).reshape(-1, 3).copy(); p += 3 * K
        luts = [np.arange(K)]
    else:
        KG = struct.unpack("<H", body[0:2])[0]; p = 2
        gpal = np.frombuffer(body[p:p + 3 * KG], np.uint8).reshape(-1, 3).copy(); p += 3 * KG
        luts = []
        for _ in range(ng):
            K = body[p] or 256; p += 1
            luts.append(np.frombuffer(body[p:p + K], np.uint8).astype(np.int64)); p += K
    idx_mode = body[p]; p += 1
    L = struct.unpack("<H", body[p:p + 2])[0]; p += 2
    tid = dec_block(body[p:p + L], tw, th, 1).astype(np.int64).ravel(); p += L
    L = struct.unpack("<I", body[p:p + 4])[0]; p += 4
    Kmax = max(len(g) for g in luts)
    idx = (dec_block2d(body[p:p + L], w, h, Kmax) if idx_mode == 1
           else dec_block(body[p:p + L], w, h, 1))
    p += L
    out = np.zeros((h, w, 3), np.int64)
    for t in range(tw * th):
        ty, tx = divmod(t, tw)
        sl = (slice(ty * ts, min((ty + 1) * ts, h)), slice(tx * ts, min((tx + 1) * ts, w)))
        out[sl] = gpal[luts[tid[t]]][idx[sl]]
    if has_alpha:
        L = struct.unpack("<I", body[p:p + 4])[0]; p += 4
        return np.clip(np.dstack([out, dec_block(body[p:p + L], w, h, 1)]), 0, 255).astype(np.uint8)
    return np.clip(out, 0, 255).astype(np.uint8)

def decode(data):
    assert data[:4] == MAGIC, "magic"
    if data[5] & 16:
        w, h = struct.unpack("<HH", data[6:10])
        return _tile_decode(data, w, h, data[10], data[11], bool(data[5] & 1), bool(data[5] & 4))
    ver, flags, w, h, qy, qc, has_alpha, has_crc, banded = header(data)
    if banded:
        k = data[12]
        body = data[13:-4] if has_crc else data[13:]
        if has_crc and (zlib.crc32(body) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
            raise ValueError("CRC mismatch")
        blobs, p = [], 0
        for _ in range(k):
            L = struct.unpack("<I", body[p:p+4])[0]; p += 4
            blobs.append(body[p:p+L]); p += L
        bh = h // k
        out = np.zeros((h, w, 4 if has_alpha else 3), np.int64)
        for i, b in enumerate(blobs):
            y0 = i * bh; hh = bh if i < k-1 else h - y0
            mode = b[0]; pp = 1
            if mode == 1:
                K = struct.unpack("<H", b[pp:pp+2])[0]; pp += 2
                pal = np.frombuffer(b[pp:pp+K*3], np.uint8).reshape(-1, 3); pp += K*3
                L = struct.unpack("<I", b[pp:pp+4])[0]; pp += 4
                out[y0:y0+hh, :, :3] = pal[dec_block(b[pp:pp+L], w, hh, 1).astype(np.uint8)]
                pp += L
            else:
                mns = struct.unpack("<3h", b[pp:pp+6]); pp += 6
                scs = b[pp:pp+3]; pp += 3
                sts = []
                for _ in range(3):
                    L = struct.unpack("<I", b[pp:pp+4])[0]; pp += 4
                    sts.append(b[pp:pp+L]); pp += L
                chans = [dec_block(sts[j], w, hh, q) * scs[j] + mns[j] for j, q in enumerate((qy, qc, qc))]
                out[y0:y0+hh, :, :3] = inv_ycocg(*chans)
            if has_alpha:
                L = struct.unpack("<I", b[pp:pp+4])[0]; pp += 4
                out[y0:y0+hh, :, 3] = dec_block(b[pp:pp+L], w, hh, 1)
        return np.clip(out, 0, 255).astype(np.uint8)
    mns = struct.unpack("<3h", data[12:18]); scs = data[18:21]; mode = data[21]
    body = data[22:-4] if has_crc else data[22:]
    if has_crc and (zlib.crc32(body) & 0xFFFFFFFF) != struct.unpack("<I", data[-4:])[0]:
        raise ValueError("CRC mismatch")
    if mode == 1:
        K = struct.unpack("<H", body[:2])[0]; p = 2
        pal = np.frombuffer(body[p:p+K*3], np.uint8).reshape(-1, 3); p += K*3
        L = struct.unpack("<I", body[p:p+4])[0]; p += 4
        rgb = pal[dec_block(body[p:p+L], w, h, 1).astype(np.uint8)]
    else:
        p = 0; sts = []
        for _ in range(3):
            L = struct.unpack("<I", body[p:p+4])[0]; p += 4
            sts.append(body[p:p+L]); p += L
        chans = [dec_block(sts[j], w, h, q) * scs[j] + mns[j] for j, q in enumerate((qy, qc, qc))]
        rgb = inv_ycocg(*chans)
    if has_alpha:
        L = struct.unpack("<I", body[p:p+4])[0]; p += 4
        return np.clip(np.dstack([rgb, dec_block(body[p:p+L], w, h, 1)]), 0, 255).astype(np.uint8)
    return np.clip(rgb, 0, 255).astype(np.uint8)
