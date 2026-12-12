# `engine/`

Clean-room C11 from-scratch LOP3 S-box synthesizers used to generate fresh,
unbiased starting circuits (seeds) for the CGP search.

## What it is built on

1. **`lop3synth`** ([`main.c`](main.c), [`build.c`](build.c), [`search.c`](search.c)):
   Built on Matthew Kwan's (2000) recursive care-mask circuit construction idea,
   generalized from 2-input gates to 3-input `LOP3` gates with a joint output
   beam and large-neighborhood search (LNS).
2. **`bsl64`** ([`bsl64/main.c`](bsl64/main.c)):
   Clean-room CPU C11 implementation of the **BSL64** selector-split algorithm
   from Sovin, Opirsky, and Komarnytsky (2025) (whose Python/PyOpenCL generator
   has no public source), built on top of `lop3synth`'s shared circuit,
   closure, and recursive-builder primitives.

## Key adaptations in our CPU BSL64 implementation

Because BSL64 builds outputs sequentially with bounded search and early
filtering, it is used here to generate **diverse starting topologies for CGP**
rather than as a standalone optimizer (see [`docs/bsl64_pilot.md`](../docs/bsl64_pilot.md)).
Compared to the GPU breadth-first expansion described in the paper, our CPU
version makes the following implementation choices:

- **Bounded CPU search instead of GPU BFS:** uses bounded 1- to 3-LUT chains,
  sampled candidates once the gate pool grows, and randomized don't-care
  completions.
- **Hybrid fallback into `lop3synth`:** reuses `circ.c`, `closure.c`, and
  `build.c` (polarity folding, masked 0/1/2-gate closure, and the bounded
  recursive builder) to finish nested selector splits when short closures fail.
- **Wider first-half & pool diversity:** sweeps coverage floors from 24 to 32
  rows, tries both polarities of primary selectors, allows up to 4 new LUTs in
  first halves, carries a beam of up to 6 distinct gate pools through the
  second output, and tries all 24 output orders per restart.
- **Signature-deduplicated seeding:** retains circuits with distinct live
  intermediate truth-table sets (modulo complement) so CGP starts from genuinely
  different circuit families.

## Files

| File | Purpose |
| --- | --- |
| [`tt.h`](tt.h) | 64-bit truth-table helpers and LOP3 immediate evaluation. |
| [`rng.h`](rng.h) | `splitmix64` + `xoshiro256**` PRNG. |
| [`circ.h`](circ.h) / [`circ.c`](circ.c) | Straight-line LOP3 circuit pool, polarity folding, and hashing. |
| [`closure.h`](closure.h) / [`closure.c`](closure.c) | Masked 0-, 1-, and 2-gate LOP3 closure primitives (`lut3_fit`, don't-care filling). |
| [`build.h`](build.h) / [`build.c`](build.c) | Kwan-style recursive care-mask builder generalized to LOP3. |
| [`search.h`](search.h) / [`search.c`](search.c) | Joint output beam, LNS ruin-and-recreate, and JSONL output (`lop3synth`). |
| [`main.c`](main.c) | `lop3synth` CLI (`synth`, `selftest`, `bench`). |
| [`bsl64/main.c`](bsl64/main.c) | Bounded CPU BSL64 seed generator. |

## Build

```bash
make -C engine mac    # builds build/lop3synth
make -C engine bsl64  # builds build/bsl64
make -C engine test   # runs lop3synth selftest
```
