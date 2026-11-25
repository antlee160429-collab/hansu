# -*- coding: utf-8 -*-
"""Pure-Python reference entropy coder (MED prediction + 250-context binary arithmetic coding).

This is the normative reference implementation.  It is bit-exact with the C
backend in ``_fast``; it is slower, and exists so the format can be used,
audited and re-implemented without a compiler.
"""
import numpy as np

HALF = 0x80000000; FQ = 0x40000000; TQ = 0xC0000000
NB = 32

class _AE:
    __slots__ = ("low", "high", "pending", "bits")
    def __init__(self):
        self.low = 0; self.high = 0xFFFFFFFF; self.pending = 0; self.bits = []
    def _out(self, b):
        self.bits.append(b)
        for _ in range(self.pending): self.bits.append(1 - b)
        self.pending = 0
    def bit(self, p0, b):
        rng = self.high - self.low + 1
        bound = (rng * p0) >> 12
        if bound < 1: bound = 1
        if bound >= rng: bound = rng - 1
        if b == 0: self.high = self.low + bound - 1
        else: self.low = self.low + bound
        while True:
            if self.high < HALF: self._out(0)
            elif self.low >= HALF: self._out(1); self.low -= HALF; self.high -= HALF
            elif self.low >= FQ and self.high < TQ: self.pending += 1; self.low -= FQ; self.high -= FQ
            else: break
            self.low = (self.low << 1) & 0xFFFFFFFF; self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
    def finish(self):
        self.pending += 1
        self._out(0) if self.low < FQ else self._out(1)
        return bytes(bytearray(np.packbits(np.array(self.bits, np.uint8)).tolist()))

class _AD:
    __slots__ = ("bits", "pos", "low", "high", "code")
    def __init__(self, data):
        self.bits = np.unpackbits(np.frombuffer(data, np.uint8)); self.pos = 0
        self.low = 0; self.high = 0xFFFFFFFF; self.code = 0
        for _ in range(32):
            self.code = (self.code << 1) | int(self._next())
    def _next(self):
        if self.pos < len(self.bits):
            b = int(self.bits[self.pos]); self.pos += 1; return b
        self.pos += 1; return 0
    def bit(self, p0):
        rng = self.high - self.low + 1
        bound = (rng * p0) >> 12
        if bound < 1: bound = 1
        if bound >= rng: bound = rng - 1
        if self.code - self.low < bound:
            b = 0; self.high = self.low + bound - 1
        else:
            b = 1; self.low = self.low + bound
        while True:
            if self.high < HALF: pass
            elif self.low >= HALF: self.low -= HALF; self.high -= HALF; self.code -= HALF
            elif self.low >= FQ and self.high < TQ: self.low -= FQ; self.high -= FQ; self.code -= FQ
            else: break
            self.low = (self.low << 1) & 0xFFFFFFFF; self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.code = ((self.code << 1) & 0xFFFFFFFF) | self._next()
        return b

def _q5(v):
    if v < -6: return -2
    if v < -2: return -1
    if v <= 2: return 0
    if v <= 6: return 1
    return 2

def _ctx(rec, y, x):
    if y == 0: return 0, (rec[0, x-1] if x > 0 else 128)
    if x == 0: return 0, int(rec[y-1, 0])
    a = int(rec[y, x-1]); b = int(rec[y-1, x]); c = int(rec[y-1, x-1])
    pred = min(a, b) if c >= max(a, b) else (max(a, b) if c <= min(a, b) else a + b - c)
    d1 = int(rec[y-1, x]) - int(rec[y-1, x-1])
    d2 = int(rec[y-1, x-1]) - int(rec[y, x-1])
    d3 = int(rec[y, x-1]) - int(rec[y-1, x])
    act = 1 if (abs(d1) + abs(d2) + abs(d3)) > 8 else 0
    ctx = (((_q5(d1) + 2) * 5 + (_q5(d2) + 2)) * 5 + (_q5(d3) + 2)) * 2 + act
    return ctx, pred

def encode(g, q=1):
    """g: 2-D uint8 array. Returns compressed bytes."""
    h, w = g.shape
    g = np.asarray(g, np.int32); rec = g.copy()
    N0 = np.ones(250 * NB, np.int32); N1 = np.ones(250 * NB, np.int32)
    enc = _AE()
    q = int(q)
    p0of = lambda i: max(1, min(4095, int((int(N0[i]) << 12) // int(N0[i] + N1[i]))))
    for y in range(h):
        for x in range(w):
            ctx, pred = _ctx(rec, y, x)
            rq = int(round((int(g[y, x]) - pred) / q))
            rec[y, x] = max(0, min(255, pred + rq * q))
            k = abs(rq).bit_length(); kk = min(k, 12); base = ctx * NB
            for i in range(kk + 1):
                idx = base + min(i, 12); bt = 1 if i < kk else 0
                enc.bit(p0of(idx), bt)
                if bt == 0: N0[idx] += 1
                else: N1[idx] += 1
            if kk > 1:
                for i in range(kk - 2, -1, -1):
                    idx = base + 18 + min(i, 7); bt = (abs(rq) >> i) & 1
                    enc.bit(p0of(idx), bt)
                    if bt == 0: N0[idx] += 1
                    else: N1[idx] += 1
            if rq != 0:
                idx = base + 26; bt = 1 if rq < 0 else 0
                enc.bit(p0of(idx), bt)
                if bt == 0: N0[idx] += 1
                else: N1[idx] += 1
    return enc.finish()

def decode(stream, h, w, q=1):
    """stream bytes -> 2-D uint8 array of shape (h, w)."""
    q = float(q); dec = _AD(stream); rec = np.zeros((h, w), np.int32)
    N0 = np.ones(250 * NB, np.int32); N1 = np.ones(250 * NB, np.int32)
    p0of = lambda i: max(1, min(4095, int((int(N0[i]) << 12) // int(N0[i] + N1[i]))))
    for y in range(h):
        for x in range(w):
            ctx, pred = _ctx(rec, y, x)
            base = ctx * NB; kk = 0
            while True:
                idx = base + min(kk, 12); bt = dec.bit(p0of(idx))
                if bt == 1:
                    N1[idx] += 1; kk += 1
                    if kk > 12: break
                else:
                    N0[idx] += 1; break
            mag = 0
            if kk > 1:
                for i in range(kk - 2, -1, -1):
                    idx = base + 18 + min(i, 7); bt = dec.bit(p0of(idx)); mag = (mag << 1) | bt
                    if bt == 0: N0[idx] += 1
                    else: N1[idx] += 1
                mag |= (1 << (kk - 1))
            elif kk == 1:
                mag = 1
            if mag > 0:
                idx = base + 26; sg = dec.bit(p0of(idx))
                if sg == 0: N0[idx] += 1
                else: N1[idx] += 1
                rq = -mag if sg else mag
            else:
                rq = 0
            rec[y, x] = max(0, min(255, int(round(pred + rq * q))))
    return rec.astype(np.uint8)
