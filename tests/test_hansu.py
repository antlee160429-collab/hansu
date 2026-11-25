# -*- coding: utf-8 -*-
import numpy as np
import pytest
import hansu
from hansu import codec, standalone, topology, index


def _img(shape, seed):
    return np.random.RandomState(seed).randint(0, 256, shape, dtype=np.uint8)


@pytest.mark.parametrize("shape", [(32, 32, 3), (97, 151, 3), (40, 200, 4), (256, 256, 3)])
@pytest.mark.parametrize("q", [(1, 1), (16, 8), (32, 16)])
def test_roundtrip_matches_encoder_reconstruction(shape, q):
    img = _img(shape, 7)
    data, rec = codec.encode(img, *q)
    assert np.array_equal(codec.decode(data), rec)


@pytest.mark.parametrize("shape", [(32, 32, 3), (97, 151, 3), (40, 200, 4)])
def test_standalone_agrees(shape):
    img = _img(shape, 11)
    data, rec = codec.encode(img, 16, 8)
    assert np.array_equal(standalone.decode(data), rec)


def test_lossless_is_exact_when_chroma_fits_8_bits():
    """q=1 is exact whenever the YCoCg channel spans fit in 255 levels,
    which is the normal case for photos and screenshots."""
    rng = np.random.RandomState(3)
    base = rng.randint(100, 160, (64, 80, 3)).astype(np.uint8)
    img = base
    data, rec = codec.encode(img, 1, 1)
    assert np.array_equal(rec[..., :3], img[..., :3])


def test_banded_and_standalone_agree():
    img = _img((512, 400, 3), 5)
    data = codec.encode_banded(img, 16, 8, k=4)
    assert np.array_equal(codec.decode_banded(data), standalone.decode(data))


def test_band_partial_decode():
    img = _img((256, 256, 3), 6)
    data = codec.encode_banded(img, 16, 8, k=4)
    full = codec.decode_banded(data)
    part = codec.decode_banded(data, band=1)
    assert np.array_equal(part[64:128], full[64:128])
    assert part[:64].max() == 0


def test_crc_detects_tampering():
    img = _img((64, 64, 3), 8)
    data, _ = codec.encode(img, 16, 8)
    bad = bytearray(data); bad[len(bad) // 2] ^= 0xFF
    with pytest.raises(ValueError):
        codec.decode(bytes(bad))


def test_palette_route_used_for_few_colours():
    pal = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]], np.uint8)
    idx = np.random.RandomState(9).randint(0, 4, (64, 64))
    img = pal[idx]
    data, rec = codec.encode(img, 16, 8)
    assert data[21] == 1  # mode byte = palette
    assert np.array_equal(rec, img)


def test_auto_route_small_image_stays_whole():
    img = _img((64, 64, 3), 12)
    data, rec, route = codec.encode_auto(img)
    assert route == "whole"
    assert np.array_equal(codec.decode_any(data), rec)


def test_signature_shape():
    img = _img((128, 96, 3), 13)
    sig = topology.signature(img)
    for key in ("size", "colors", "flat_ratio", "edge_density", "period_x",
                "period_y", "gray_entropy", "family", "codec"):
        assert key in sig
    assert sig["size"] == [128, 96]
    assert topology.distance(sig, sig) == pytest.approx(0.0)


def test_index_query_returns_self_first(tmp_path):
    from PIL import Image
    d = tmp_path / "imgs"; d.mkdir()
    for i, c in enumerate([(2, 2), (16, 16), (64, 64)]):
        Image.fromarray(_img((c[0] * 8, c[1] * 8, 3), i + 20)).save(d / f"n{i}.png")
    lib = index.build(str(d))
    assert len(lib) == 3
    some = next(iter(lib)); s = lib[some]
    assert index.query(lib, s, 1)[0][1] == some


@pytest.mark.slow
def test_python_backend_bit_exact_with_c():
    from hansu import _arith, _fast
    if not _fast.available():
        pytest.skip("C backend not built")
    g = _img((96, 128, 3), 21)[..., 0]
    for q in (1, 8, 24):
        assert _arith.encode(g, q) == _fast.encode(g, q)
        assert np.array_equal(_arith.decode(_arith.encode(g, q), *g.shape, q), _fast.decode(_fast.encode(g, q), *g.shape, q))


def test_many_colours_does_not_use_uint8_index():
    """Regression: a palette route with K > 256 used to wrap the uint8 index plane
    silently, producing garbage at PSNR 4.5 dB."""
    img = np.random.RandomState(31).randint(0, 256, (72, 88, 3), dtype=np.uint8)
    data, rec = codec.encode(img, 16, 8)
    assert data[21] == 0  # predictive route, not palette
    mse = float(np.mean((img.astype(float) - rec.astype(float)) ** 2))
    assert mse < 400.0  # better than 24 dB for 8-bit data


def test_banded_many_colours_is_sane():
    img = np.random.RandomState(32).randint(0, 256, (256, 256, 3), dtype=np.uint8)
    data = codec.encode_banded(img, 16, 8, k=4)
    rec = codec.decode_banded(data)
    mse = float(np.mean((img.astype(float) - rec.astype(float)) ** 2))
    assert mse < 400.0


# ---------------- HS2 v4: tile-level local palettes (mode 3) ----------------

def _checker(n=256, ts=32, pal=None):
    pal = pal or np.array([[10, 20, 30], [200, 40, 50], [60, 160, 90], [240, 230, 120],
                           [30, 60, 200], [120, 60, 180], [250, 250, 250], [90, 90, 100]], np.uint8)
    y, x = np.mgrid[0:n, 0:n]
    return pal[((x // ts) + (y // ts)) % len(pal)].astype(np.uint8)


@pytest.mark.parametrize("ts", [8, 16, 32, 64])
def test_tile_mode_roundtrip_and_standalone(ts):
    img = _checker(256, 32)
    data, rec, st = codec.encode_tiled(img, ts)
    assert np.array_equal(rec, img)                 # lossless by construction
    assert np.array_equal(codec.decode(data), rec)
    assert np.array_equal(standalone.decode(data), rec)
    assert data[5] & codec.F_TILE


def test_tile_mode_non_square_and_alpha():
    rng = np.random.RandomState(41)
    idx = rng.randint(0, 6, (151, 97))
    pal = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255],
                    [255, 255, 0], [80, 80, 80]], np.uint8)
    alpha = np.full(idx.shape, 240, np.uint8)
    img = np.dstack([pal[idx], alpha])
    data, rec, st = codec.encode_tiled(img, 16)
    assert np.array_equal(rec, img)
    assert np.array_equal(standalone.decode(data), rec)
    assert np.array_equal(codec.decode(data), rec)


def test_tile_route_never_costs_more_than_the_alternatives():
    rng = np.random.RandomState(42)
    for img in (_checker(256, 32), _img((256, 256, 3), 43)):
        base, _, _ = codec.encode_auto(img, 16, 8, tile=False)
        best, rec, route = codec.encode_auto(img, 16, 8, tile=True)
        assert len(best) <= len(base)
        assert np.array_equal(codec.decode_any(best), rec)


def test_tile_side_info_is_reportable():
    data, rec, st = codec.encode_tiled(_checker(256, 32), 32)
    for key in ("header", "global_table", "group_tables", "tilemap_stream",
                "index_stream", "side_info", "ng", "ts"):
        assert key in st
    assert st["side_info"] + st["tilemap_stream"] + st["header"] <= len(data)


# ---------------- HS2 v5: 2-D neighbourhood context on index planes (idx_mode 1) ----------------

def _glyph_plane(n=128, k=5):
    rng = np.random.RandomState(51)
    pal = rng.randint(0, 256, (k, 3)).astype(np.uint8)
    idx = np.zeros((n, n), int)
    for _ in range(6):                                  # flat rectangles with hard edges
        y0, x0 = rng.randint(0, n - 20, 2)
        hh, ww = rng.randint(8, n // 3, 2)
        idx[y0:y0 + hh, x0:x0 + ww] = rng.randint(0, k)
    return pal[idx]


def test_index_2d_context_wins_and_roundtrips():
    from hansu import idx2d
    img = _glyph_plane()
    data, rec, st = codec.encode_tiled(img, 32)
    assert st["idx_mode"] == 1                        # encoder chose the 2-D model
    assert np.array_equal(rec, img)
    assert np.array_equal(codec.decode(data), rec)
    assert np.array_equal(standalone.decode(data), rec)


def test_index_2d_model_is_bit_exact_both_implementations():
    """codec. idx2d.encode vs standalone.dec_block2d (two independent implementations)."""
    from hansu import idx2d, standalone as SA
    pal = np.array([[0, 0, 0], [200, 30, 40], [40, 170, 90], [250, 240, 110]], np.uint8)
    rng = np.random.RandomState(52)
    idx = np.zeros((64, 80), int)
    for _ in range(5):
        y0, x0 = rng.randint(0, 50, 2)
        idx[y0:y0 + rng.randint(6, 30), x0:x0 + rng.randint(6, 30)] = rng.randint(0, 4)
    plane = idx.astype(np.uint8)
    st = idx2d.encode(plane, 4)
    assert np.array_equal(SA.dec_block2d(st, plane.shape[1], plane.shape[0], 4), plane)


def test_index_2d_never_beats_itself_into_a_larger_stream():
    """Encoder picks the smaller of legacy / 2-D per stream, so neither is forced."""
    img = _checker(256, 32)
    data, rec, st = codec.encode_tiled(img, 32)
    assert np.array_equal(rec, img)
    assert st["index_stream"] <= 10
