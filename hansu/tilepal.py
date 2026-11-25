# -*- coding: utf-8 -*-
"""Tile-level local palettes (HS2 v4, mode 3) — planning half.

The image is cut into ``ts x ts`` tiles.  Every tile gets a *local* palette
(index 0 = the tile's most frequent colour, so flat area is index 0 everywhere,
which is what makes a MED-coded index plane cheap).  Tiles with similar colour
sets share one palette *group*; each group is stored as a list of ids into one
image-global colour table, so a palette entry costs 1 byte instead of 3.

Byte layout lives in ``codec.py`` (encoder) and ``standalone.py`` (decoder); the
normative description is docs/HS2-format.md §4b.
"""
import numpy as np

KMAX = 256
MAX_GROUPS = 16


def keys(rgb):
    a = rgb.astype(np.int64)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def rgb_of(k):
    k = np.asarray(k, np.int64)
    return np.stack([(k >> 16) & 255, (k >> 8) & 255, k & 255], 1).astype(np.uint8)


def plan(rgb, ts, kmax=KMAX, max_groups=MAX_GROUPS):
    """Return a plan dict, or None if the image is unsuitable for mode 3."""
    h, w = rgb.shape[:2]
    th, tw = -(-h // ts), -(-w // ts)
    K = keys(rgb)
    tiles = []
    for ty in range(th):
        for tx in range(tw):
            uk = np.unique(K[ty * ts:(ty + 1) * ts, tx * ts:(tx + 1) * ts])
            if uk.size > kmax:
                return None
            tiles.append(uk)

    groups = []                      # list of sorted key arrays
    tid = np.zeros(len(tiles), np.int32)
    for i, uk in enumerate(tiles):
        best_gi, best_union, best_ov = -1, None, -1
        for gi, gk in enumerate(groups):
            u = np.union1d(gk, uk)
            if u.size > kmax:
                continue
            ov = gk.size + uk.size - u.size
            if ov > best_ov:
                best_gi, best_union, best_ov = gi, u, ov
        if best_gi >= 0 and best_ov * 2 >= uk.size:
            groups[best_gi] = best_union
            tid[i] = best_gi
        else:
            if len(groups) >= max_groups:
                return None
            groups.append(uk)
            tid[i] = len(groups) - 1

    allk = np.unique(np.concatenate(groups))
    if allk.size > 65535:
        return None
    KG = int(allk.size)

    # per-group frequency, for local ordering (most frequent = local index 0)
    counts = [np.zeros(g.size, np.int64) for g in groups]
    for i, uk in enumerate(tiles):
        gi = tid[i]
        counts[gi][np.searchsorted(groups[gi], uk)] += 1

    off = np.cumsum([0] + [g.size for g in groups])
    gid = np.searchsorted(allk, np.concatenate(groups)) if off[-1] else np.zeros(0, np.int64)
    pal_gid = []
    for gi, gk in enumerate(groups):
        # local index = rank of the colour inside the global table -> a colour
        # keeps a consistent index across groups, which keeps the MED index
        # plane's residuals small at tile borders (measured: 326 vs 359 B on icon)
        order = np.argsort(gk)
        pal_gid.append(gid[off[gi] + order].astype(np.uint16))

    return {"ts": ts, "th": th, "tw": tw, "tid": tid, "ng": len(groups),
            "allk": allk, "KG": KG, "pal_gid": pal_gid, "n_tiles": len(tiles),
            "tiles": tiles}

def force_single(p):
    """Collapse every tile onto one palette (the whole-image colour set)."""
    if p is None:
        return None
    allk = p["allk"]
    q = dict(p); q["ng"] = 1; q["tid"] = np.zeros(p["n_tiles"], np.int32)
    q["pal_gid"] = [np.arange(allk.size, dtype=np.uint16)]
    return q


def index_plane(rgb, p):
    """Map every pixel to its tile-local palette index."""
    h, w = rgb.shape[:2]
    ts, tw, tid = p["ts"], p["tw"], p["tid"]
    gpos = np.searchsorted(p["allk"], keys(rgb))
    gpos = np.clip(gpos, 0, max(p["KG"] - 1, 0))
    out = np.zeros((h, w), np.uint8)
    for t in range(p["n_tiles"]):
        ty, tx = divmod(t, tw)
        sl = (slice(ty * ts, min((ty + 1) * ts, h)), slice(tx * ts, min((tx + 1) * ts, w)))
        gl = p["pal_gid"][tid[t]]
        lut = np.zeros(max(p["KG"], 1), np.uint8)
        lut[gl] = np.arange(gl.size, dtype=np.uint8)
        out[sl] = lut[gpos[sl]]
    return out


def rebuild(allk, pal_gid, tid, idx, h, w, ts, tw):
    palf = [rgb_of(allk[gl]) for gl in pal_gid]
    rec = np.zeros((h, w, 3), np.uint8)
    for t in range(len(tid)):
        ty, tx = divmod(t, tw)
        sl = (slice(ty * ts, min((ty + 1) * ts, h)), slice(tx * ts, min((tx + 1) * ts, w)))
        rec[sl] = palf[tid[t]][idx[sl]]
    return rec
