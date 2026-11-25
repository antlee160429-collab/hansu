# -*- coding: utf-8 -*-
"""Index-plane coding with a 2-D neighbourhood context (HS2 v5, index planes only).

Motivation (measured): the legacy model derives its context from the *gradients*
of three neighbours.  On an index plane the values are palette labels, not
luma, so a gradient is a label difference — meaningless.  What is meaningful is
*which labels* the left and top neighbours carry, so the context here is the
exact pair (L, T).

    ctx = L * (K+1) + T        L, T in [0, K];  K means "outside the image"
    nctx = (K+1)^2             (K <= 16 -> at most 289 contexts)

Prediction is unchanged: the same MED rule from the format, applied to labels.
Residual magnitude/sign coding is unchanged: the §8 32-slot layout, q = 1.

Only the context mapping changes, which is why this is a separate model id in
the stream (``idx_mode``) rather than a silence-affecting change to §8.
"""
import numpy as np
from . import _arith as AR

HALF = AR.HALF; FQ = AR.FQ; TQ = AR.TQ; NB = AR.NB


def supported(K):
    return 1 <= K <= 16


def _ctxpred(rec, y, x, K):
    L = int(rec[y, x - 1]) if x > 0 else K
    T = int(rec[y - 1, x]) if y > 0 else K
    TL = int(rec[y - 1, x - 1]) if (x > 0 and y > 0) else K
    ctx = L * (K + 1) + T
    if L == K:
        pred = 0 if T == K else T
    elif T == K:
        pred = L
    else:
        if TL >= max(L, T):
            pred = min(L, T)
        elif TL <= min(L, T):
            pred = max(L, T)
        else:
            pred = L + T - TL
    return ctx, pred


def encode(g, K):
    """g: 2-D uint8 index plane, values in [0,K). Returns bytes."""
    h, w = g.shape
    K = int(K)
    if not supported(K):
        raise ValueError("2-D index context supports K <= 16")
    g = np.asarray(g, np.int32)
    rec = np.zeros((h, w), np.int32)
    nb = (K + 1) * (K + 1)
    N0 = np.ones(nb * NB, np.int32); N1 = np.ones(nb * NB, np.int32)
    enc = AR._AE()
    for y in range(h):
        for x in range(w):
            ctx, pred = _ctxpred(rec, y, x, K)
            v = int(g[y, x])
            rec[y, x] = v
            rq = v - pred
            k = abs(rq).bit_length(); kk = min(k, 12); base = ctx * NB
            for i in range(kk + 1):
                idx = base + min(i, 12); bt = 1 if i < kk else 0
                p0 = max(1, min(4095, (int(N0[idx]) << 12) // int(N0[idx] + N1[idx])))
                enc.bit(p0, bt)
                if bt == 0: N0[idx] += 1
                else: N1[idx] += 1
            if kk > 1:
                for i in range(kk - 2, -1, -1):
                    idx = base + 18 + min(i, 7); bt = (abs(rq) >> i) & 1
                    p0 = max(1, min(4095, (int(N0[idx]) << 12) // int(N0[idx] + N1[idx])))
                    enc.bit(p0, bt)
                    if bt == 0: N0[idx] += 1
                    else: N1[idx] += 1
            if rq != 0:
                idx = base + 26; bt = 1 if rq < 0 else 0
                p0 = max(1, min(4095, (int(N0[idx]) << 12) // int(N0[idx] + N1[idx])))
                enc.bit(p0, bt)
                if bt == 0: N0[idx] += 1
                else: N1[idx] += 1
    return enc.finish()


def decode(stream, h, w, K):
    K = int(K)
    if not supported(K):
        raise ValueError("2-D index context supports K <= 16")
    dec = AR._AD(stream)
    rec = np.zeros((h, w), np.int32)
    nb = (K + 1) * (K + 1)
    N0 = np.ones(nb * NB, np.int64); N1 = np.ones(nb * NB, np.int64)
    for y in range(h):
        for x in range(w):
            ctx, pred = _ctxpred(rec, y, x, K)
            base = ctx * NB; kk = 0
            while True:
                idx = base + min(kk, 12)
                p0 = max(1, min(4095, (int(N0[idx]) << 12) // int(N0[idx] + N1[idx])))
                bt = dec.bit(p0)
                if bt == 1:
                    N1[idx] += 1; kk += 1
                    if kk > 12: break
                else:
                    N0[idx] += 1; break
            mag = 0
            if kk > 1:
                for i in range(kk - 2, -1, -1):
                    idx = base + 18 + min(i, 7)
                    p0 = max(1, min(4095, (int(N0[idx]) << 12) // int(N0[idx] + N1[idx])))
                    bt = dec.bit(p0); mag = (mag << 1) | bt
                    if bt == 0: N0[idx] += 1
                    else: N1[idx] += 1
                mag |= (1 << (kk - 1))
            elif kk == 1:
                mag = 1
            if mag > 0:
                idx = base + 26
                p0 = max(1, min(4095, (int(N0[idx]) << 12) // int(N0[idx] + N1[idx])))
                sg = dec.bit(p0)
                if sg == 0: N0[idx] += 1
                else: N1[idx] += 1
                rq = -mag if sg else mag
            else:
                rq = 0
            rec[y, x] = pred + rq
    return rec.astype(np.uint8)
