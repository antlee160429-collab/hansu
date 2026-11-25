# Contributing

## Setup

```bash
git clone https://github.com/<owner>/hansu.git
cd hansu
pip install -e ".[test]"
python -m hansu.build_c        # optional but recommended
pytest -q                      # 26 tests, ~12 s with the C backend
```

## What is worth changing

In rough order of value:

1. **A real third-party decoder.** The strongest contribution this project can
   receive. Implement HS2 v3 in Rust/C/Go from `docs/HS2-format.md` alone and
   add it to a `third_party/` directory with a conformance run against the
   streams `tests/` produces. If two independent implementations agree, the
   format is real.
2. **Entropy model improvements on anti-aliased content.** Currently the
   clearest loss against WebP lossless (2× on text). The index plane uses a
   single linear MED context; a 2-D neighbourhood context is untried.
3. **Band selection by content.** `encode_auto` splits at 1024² unconditionally,
   which costs 20 B×8 on very low-entropy images. A size-aware decision would fix
   a known regression.
4. **Other bindings** (wasm, C API) so the codec can be used outside Python.

## Rules for format changes

The format has a version byte for a reason.

- Adding a route: new `mode` value, bump `VER`, update `docs/HS2-format.md`,
  update **both** `codec.py` and `standalone.py`, add a test that decodes a
  stream produced by the *old* version if you claim compatibility.
- Never change the arithmetic coder or context layout without bumping `VER`.
  Old streams must remain decodable by a decoder that branches on `VER`.
- Every new route needs: a round-trip test, a cross-check against
  `standalone.py`, and a line in the benchmark table.

## Code expectations

- The pure-Python path (`_arith.py`) is normative. If you change coding logic,
  change it there first, then mirror it in `_hs_ac.c`, then assert both produce
  identical bytes (`pytest -m slow`).
- No new dependencies beyond numpy and Pillow in the core package.
- Keep `hansu/` under ~1 500 lines total. This is a small codec, not a framework.

## Benchmark claims

Any PR that says "smaller" must include the before/after row from

```bash
python benchmarks/make_set.py
python benchmarks/bench.py benchmarks/set/set256
```

Regenerating the set is deterministic; numbers must match to the byte.

## PR checklist

- [ ] `pytest -q` passes
- [ ] `pytest -q -m slow` passes (requires the C backend)
- [ ] `python -m hansu.cli info` prints the expected backend
- [ ] If the format changed: `docs/HS2-format.md` updated, `VER` bumped
- [ ] If size changed: benchmark table row included

## Licence

Contributions are accepted under MIT.
