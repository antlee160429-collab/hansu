# HS2 bitstream format — version 5

The decoder accepts `version ∈ {3, 4, 5}` and branches on `flags` and on the
`idx_mode` byte of the tile body.

- v4 added mode 3 (tile-level local palettes).
- v5 added `idx_mode` on the tile's index plane (§4c): 0 = legacy gradient
  context, 1 = 2-D neighbourhood context. v4 tile streams are not produced any
  more and are not decoded; only legacy-mode streams of v3/v4 survive.

This document is normative. `hansu/standalone.py` is an independent decoder
written from this text alone; if it disagrees with `hansu/codec.py`, the format
description is wrong somewhere.

All multi-byte integers are **little-endian**. "u16" is an unsigned 16-bit
integer, "i16" signed 16-bit, "u8" unsigned 8-bit, "u32" unsigned 32-bit.

## 1. Stream layout

```
+--------+-------+--------+
| header | body  | crc32? |
+--------+-------+--------+
```

`crc32?` is present only when flag bit 2 is set. It is the zlib CRC-32 of the
whole `body`, stored as u32.

## 2. Header

```
offset  size  field
0       4     magic = "HS2\0"
4       1     version = 3
5       1     flags
6       2     width  (u16)
8       2     height (u16)
10      1     qy      (u8)
11      1     qc      (u8)
```

Flags:

| bit | mask | meaning |
|---|---|---|
| 0 | 1 | alpha plane present |
| 2 | 4 | CRC32 trailer present |
| 3 | 8 | banded mode |
| 4 | 16 | tile-palette mode (header layout §2.3) |

### 2.1 Whole-image header continuation (banded flag clear)

```
12      6     mns   = 3 × i16   (channel minima)
18      3     scales = 3 × u8  (channel quantisation scale, 1/2/4)
21      1     mode  (0 = predictive, 1 = palette)
```

### 2.3 Tile-palette header (flag bit 4 set)

A tile stream uses a **12-byte** header and no whole-image mode byte:

```
offset  size  field
0       4     magic = "HS2\0"
4       1     version = 4
5       1     flags   (bit 4 set; bits 0 and 2 as usual)
6       2     width  (u16)
8       2     height (u16)
10      1     ts     tile size (8, 16, 32, 64, 128)
11      1     ng     number of palette groups (1..16)
```

Bits 3 (banded) and the whole-image `qy`/`qc`/`mns`/`scale` fields are absent:
the tile route is always lossless, so they carry no information.

### 2.2 Banded header continuation (banded flag set)

```
12      1     k  (number of bands)
```

Each band's blob follows, each prefixed with a u32 length, k times.

## 3. Mode 0 — predictive body

Three byte streams, each prefixed with its u32 length, in order Y, Cg, Co.

Each stream is an arithmetic-coded plane of **quantised** values:

```
s[i] = clamp(round((c[i] - mn) / sc), 0, 255)      # sc ∈ {1, 2, 4}
```

The decoder reconstructs `c[i] = decoded[i] * sc + mn`, then applies the
inverse YCoCg-R transform.

## 4. Mode 1 — palette body

```
u16   K        number of palette entries
3*K   palette  RGB triples
u32   L        length of the index stream
L     stream   arithmetic-coded index plane (q = 1, lossless)
```

The index plane is coded with the same arithmetic coder and the same context
model; the palette is looked up afterwards.

## 4b. Mode 3 — tile-level local palettes (flag bit 4)

The image is cut into `ceil(h/ts) × ceil(w/ts)` tiles, row-major; the last
column/row of tiles is clipped to the image. Every tile is painted from a
**local palette**, and each local palette is a *group*. Groups are numbered
`0..ng-1` in stream order.

Body layout:

```
if ng == 1:
    u8      K        1..255 entries; 0 means 256
    3*K     RGB      palette entries in ascending (R,G,B) key order
else:
    u16     KG       size of the image-global colour table
    3*KG    RGB      global table, ascending key order
    ng × { u8 K (0 = 256); K × u8 global-id }
u8      idx_mode 0 = legacy §8 context, 1 = 2-D context (§4c)
u16     L        length of the tile-id map stream
L       stream   tile-id map, height = ceil(h/ts), width = ceil(w/ts), q = 1
u32     L        length of the index-plane stream
L       stream   index plane, height h, width w, q = 1, model per `idx_mode`
u32 L + stream   alpha plane (only when flag bit 0 is set)
```

Rules a decoder must apply, in order:

1. Decode the tile-id map (§8 context model, `q = 1`). `tid[t]` for tile
   `t = ty*tw + tx` gives the group of that tile.
2. Decode the index plane (§8, `q = 1`). For a pixel at `(x, y)` the local
   index is `i`, and its colour is `group[tid[t]].entry[i]`.
3. `ng == 1` means every tile shares the single palette; entry `i` is the
   `i`-th palette triple in the order stored.

The local index plane is not re-quantised and never clipped: the route is
**lossless by construction**, and the palette lookup is a bijection, so
`decode(encode(x)) == x`.

A colour that appears in two groups may have different local indices; encoders
SHOULD order every group by ascending global-table id, which keeps the MED
prediction across tile borders small (measured 326 B vs 359 B on an icon grid).

Side information of this mode is exactly: the 12-byte header, the global table
(or the single palette), the `ng` group lists, and the tile-id map stream.
`stats` returned by the encoder reports each of these separately.

## 4c. idx_mode 1 — 2-D neighbourhood context for index planes

The legacy §8 context is derived from the *gradients* of three neighbours. On an
index plane those values are palette labels, so a gradient is a label
difference and carries little information. Mode 1 replaces the context only:

```
L  = index at (x-1, y), or K when x == 0
T  = index at (x, y-1), or K when y == 0
TL = index at (x-1, y-1), or K when x == 0 or y == 0
ctx = L * (K+1) + T                     nctx = (K+1)^2
```

`K` is the alphabet size of the plane: the single palette's entry count when
`ng == 1`, otherwise the largest group size (`max(len(group))`). Mode 1 is only
legal for `K <= 16`; the encoder must fall back to `idx_mode = 0` otherwise.

Prediction is unchanged (§9, MED over labels, with `pred = 0` when both `L` and
`T` are outside). Residual coding is unchanged (§8 slot layout, `q = 1`,
clamped to nothing: the plane is exact).

```
if L == K:  pred = 0 if T == K else T
elif T == K: pred = L
else:
    if TL >= max(L, T):  pred = min(L, T)
    elif TL <= min(L, T): pred = max(L, T)
    else:                pred = L + T - TL
```

The encoder tries both `idx_mode` values and keeps the smaller stream, so mode 1
is never forced (it loses on planes that are nearly free, e.g. a checker whose
tiles are single colours: 81 contexts each need to warm up).

**Colour cache — measured and rejected.** A VP8L-style MTF cache (8 entries,
hit flag + 3 position bits) was implemented and measured on the four
index-plane-heavy images: it costs 668 B where the legacy model costs 326 B
(icon), 898 vs 598 (circles), 570 vs 176 (ui), 8 930 vs 42 (stripes4). The
reason is arithmetic, not tuning: on these planes the cache hits 99.98–99.99% of
pixels, so a position must be coded almost every pixel, while MED already codes
those pixels at ~0.01 bits. A cache is worth its flag only when the base coder
is expensive per pixel (VP8L codes 24+ bits of ARGB; this coder codes a label).

## 5. Alpha plane

When flag bit 0 is set, one extra arithmetic-coded plane (q = 1) follows the
main body, prefixed with its u32 length.

## 6. Banded mode (flag bit 3)

The image is split into `k` horizontal bands. Each band is an independent
stream so that a band can be decoded alone and bands can be decoded in
parallel. Band *i* covers rows `[i*bh, (i+1)*bh)` where `bh = height // k`;
the last band takes the remainder.

Each band blob:

```
u8  mode  0 = predictive, 1 = palette
...        same layout as §3/§4 but with the band's own height,
           and with palette/predictive already compared by the encoder
u32 L       (alpha only) length of the band's alpha stream
L   stream
```

## 7. Arithmetic coder

State: `low`, `high` (32-bit inclusive range), `value` (decoder). Coding of a
binary decision with probability of 0 given as a 12-bit `p0`:

```
rng   = high - low + 1
bound = (rng * p0) >> 12
if bound < 1: bound = 1
if bound >= rng: bound = rng - 1
bit 0: high = low + bound - 1
bit 1: low  = low + bound
```

Renormalisation after every decision:

```
while True:
    if high < 0x80000000:            pass
    elif low >= 0x80000000:          low -= 0x80000000; high -= 0x80000000; value -= 0x80000000
    elif low >= 0x40000000 and high < 0xC0000000: low -= 0x40000000; high -= 0x40000000; value -= 0x40000000
    else: break
    low = (low << 1) & 0xFFFFFFFF
    high = ((high << 1) | 1) & 0xFFFFFFFF
    value = ((value << 1) & 0xFFFFFFFF) | next_bit
```

The encoder emits 0 bits with an E3-style pending-ones counter and flushes at
`finish()`; trailing zero bytes need not be stored.

**Overflow note:** `high - low + 1` can be exactly 2^32 when
`low = 0, high = 0xFFFFFFFF`. The reference C implementation keeps these
values in `uint64_t` and masks with `0xFFFFFFFF` after shifting; a 32-bit
implementation overflows to zero and produces a non-conforming stream.

## 8. Context model

250 contexts = 5 gradient classes × 5 × 5 × 2 activity classes. Each context
owns 32 binary probability slots, all initialised to (N0, N1) = (1, 1).

For pixel (x, y) with reconstructed neighbours:

```
a = rec[y, x-1], b = rec[y-1, x], c = rec[y-1, x-1]
d1 = b - c, d2 = c - a, d3 = a - b
act = 1 if |d1| + |d2| + |d3| > 8 else 0
ctx = (((q5(d1)+2)*5 + (q5(d2)+2))*5 + (q5(d3)+2))*2 + act
q5(v) = -2 if v < -6; -1 if v < -2; 0 if v <= 2; 1 if v <= 6; else 2
```

On the first row and first column the context is 0.

Slot layout inside a context:

| slot | meaning |
|---|---|
| `min(i, 12)` | unary terminator for magnitude bit-length i |
| `18 + min(i, 7)` | refinement bit i of the magnitude |
| `26` | sign bit (0 = positive) |

Probability is `p0 = (N0 << 12) // (N0 + N1)`, clamped to [1, 4095]. After
coding a bit, the matching counter is incremented.

## 9. Prediction

```
if y == 0: pred = rec[y, x-1] if x > 0 else 128
elif x == 0: pred = rec[y-1, 0]
else:
    a, b, c as in §8
    if c >= max(a, b): pred = min(a, b)
    elif c <= min(a, b): pred = max(a, b)
    else: pred = a + b - c
```

Residual `e = value - pred`; transmitted as `rq = round(e / q)` (integer q ≥ 1,
q = 1 means lossless). Reconstruction: `rec = clamp(pred + rq*q, 0, 255)`.

Magnitude coding: unary length `k = bit_length(|rq|)`, capped at 12; then
`k-1` refinement bits (most significant first, the top bit is implied).

## 10. Colour transform (YCoCg-R)

```
Co = R - B;  t = B + (Co >> 1);  Cg = G - t;  Y = t + (Cg >> 1)
t = Y - (Cg >> 1);  G = Cg + t;  B = t - (Co >> 1);  R = B + Co
```

Exact integer arithmetic, no rounding, fully reversible.

## 11. Conformance

A decoder conforms if, for every stream this encoder produces,
`decode(encode(x)) == encoder_reconstruction(x)` pixel for pixel. Both the
package decoder and `standalone.py` must satisfy this; the test suite checks
it on square, non-square and alpha images, whole and banded.
