# SASS immediate-patcher for the specialized DES sweep kernel

One `nvcc`-built **template cubin per depth** reproduces every per-slab
specialized counter-sweep cubin **byte-for-byte** by poking one LOP3
LUT-immediate byte per varying gate, so a full-keyspace sweep never recompiles.
Targets the incumbent **3464 set** (`results/cgp_s5s3/assembled.json`).

Code: [`scripts/sweep_patch.py`](../../scripts/sweep_patch.py) (build template /
patch / byte-verify / emit GPU-verify manifest).

## Why one template per depth works

The counter-sweep kernel (`scripts/sweep_kernel.sweep_source`, nvcc,
`des_ours_sweep`) fixes the top `51 − L` key bits as compile-time constants for
a key-prefix slab. Those bits enter DES only through the B⊕K key XOR, so after
`specialize` + `map_netlist` + `eliminate`:

- **Topology is identical across every slab at a fixed depth** — only the 8-bit
  LOP3 immediates change. Verified in pure Python on the 3464 set:

  | L | netlist gates | gates whose immediate varies | max const-bits a gate depends on |
  |---|---:|---:|---:|
  | 16 | 3115 | 1381 | 3 |
  | 20 | 3161 | 1207 | 3 |
  | 24 | 3203 | 1048 | 3 |

- On the cubins themselves, **every byte that differs between two slabs sits at
  byte 9 of a 16-byte `LOP3.LUT` instruction** (sm_75). Two L16 slabs
  (BASE `5A…` vs `A5…`) differed in 1280 bytes, all at offset 9, all inside
  `.text.des_ours_sweep`; nothing else moved. (SASS has 3131 `LOP3.LUT` — the
  3115 gates plus 16 compiler-synthesized ones that never vary.)

Because each gate's immediate depends on ≤3 constant key bits, a tiny per-gate
lookup table turns the per-slab immediate vector from a ~320 ms re-synthesis
into a ~0.6 ms array fill.

## Verification (3464 set)

- **Host byte-identity (the core proof):** `patch(template, base)` equals a
  freshly nvcc-compiled slab cubin **byte-for-byte** on held-out random bases
  never seen during calibration: **L16 16/16, L20 12/12, L24 12/12**. The
  template build also reconstructs all 25 calibration slabs exactly and
  self-checks the fast immediate table against the slow ground truth on 256
  random bases.
- **GPU (RTX 2080 Super, un-throttled):** patched vs freshly-compiled cubins
  produced **identical outputs (20/20 sample sections)**, and patched output
  matched the Python DES reference (25-fold crypt of the original netlist)
  **20/20** across 4 bases at L16.

## Costs

- **Template build (one-time per depth):** ~75 s (immediate-table discovery +
  compiling 25 calibration slabs in one docker run). Never repeated.
- **Per-slab patch:** ~0.68 ms on one CPU core (fast immediate table 0.64 ms +
  byte poke; `patch_into` reuses one buffer to skip the 56 KB copy). ~1500
  slabs/s/core naively; a Gray-code incremental re-poke (only gates whose
  changed const bit moved) or a vectorized table would reach µs — not needed at
  the operating point below.
- **GPU module turnover (single-entry sweep cubin, measured):** load ≈
  0.07–0.23 ms, getFunction ≈ 0.10 ms, unload ≈ 0.03–0.11 ms ⇒ **≈0.16–0.44 ms
  per slab**, and hideable behind the previous slab's compute.

## The economics — does this cut LOP3 *run*? (the question that matters)

**The patcher itself does not reduce executed LOP3.** It reproduces nvcc's exact
SASS, so a patched slab runs the identical instruction stream the compiler would
have emitted. What cuts executed work is **specialization** (re-eliminating after
baking the constant key bits), and the patcher's whole value is that it makes
specialization **usable across a full 2⁵⁶ sweep without the 2³¹–2³⁵ impossible
recompiles.**

Specialization's executed-LOP3 saving is real and measured. At the realistic
operating depth L20: respecialized **spec_L20 = 3181 LOP3** vs the recompile-free
counter-sweep **sweep_L20 = 3440 LOP3** — **−7.5 % executed LOP3/key**, worth
**+8.9 % throughput** (2218.6 vs 2038.1 Mc/s sustained, [`gpu_bench_3464.md`](gpu_bench_3464.md)).

### No cross-slab computation sharing is possible
Under SIMT a warp runs one instruction stream over its lanes; the 32-way bitslice
inside a thread is the only shared computation. Two different slabs hold
different key prefixes, so the same register at the same PC holds different data —
a LOP3 with an identical truth table still produces different results and must
execute per slab. The two candidate levers do **not** cut executed LOP3:

- **Promote a fixed bit to a thread-index bit (L→L+1).** Halves module loads but
  *adds* ~12 LOP3/key (spec LOP3 grows ~12 per unfixed bit: 3131→3181→3227 over
  L16→20→24). Since turnover is already negligible at the operating point, this
  is net-negative for the ALU-bound DES25 sweep.
- **Two patched entry points in one cubin.** Shares only the module load; each
  entry still executes its own LOP3. This is just batching, already achieved by
  using large slabs (high L).

## Realistic full 2⁵⁶ sweep estimate *with the patcher*

Compute days = 2⁵⁶ / (rate · 86400·10⁶). Turnover/patch fold in per slab
(2⁵¹⁻ᴸ slabs); both are hideable behind compute at the operating depth.

**Crucial correction to the headline:** the benchmark's "spec_L16 = 2260 Mc/s
(+23.5 %)" was measured with the launch grid padded to 2²² threads. A *real* L16
slab has only 2¹⁶ distinct sections, so it is occupancy-starved: measured
**1913 Mc/s** at gws 2¹⁶ vs 2329 at 2²² (saturation is reached by ~2¹⁸). Low-L
slabs are therefore the wrong operating point — they are both slower per key and
multiply module loads and patch work. The sweet spot is the smallest L that
still saturates the GPU (~L20).

### DES25 / crypt(3) — the project metric (ALU-bound ⇒ the patcher pays off)

| Configuration | Mc/s (sustained) | LOP3/key | 2⁵⁶-crypt days | realizable full sweep? |
|---|---:|---:|---:|:--|
| JtR generic | 1830 | 3856 | 456 | yes (baseline) |
| cgp3464 generic (loaded keys) | 1990 | 3464 | 419 | yes |
| counter-sweep, no respecialization | 2057 | 3429 | 405 | yes (prior best realizable) |
| **patcher, spec @ L20 (operating pt)** | **2219** | **3181** | **≈376** | **yes — this work** |
| spec @ L24 | 2182 | 3227 | 382 | yes (patcher) |
| spec @ L16, *real* 2¹⁶ slab | ~1865 | 3131 | 447 | yes but occupancy-starved |
| spec_L16 "sustained, padded grid" | 2260 | 3131 | 369 | **no** (needs 2³⁵ cubins *and* the grid is padded) |

At L20: 2³¹ slabs; serial turnover ≈ 10 days (hideable → ~0), patch CPU ≈ 17
day·core (overlapped with the GPU, or Gray-code to ~0). **Net realizable full
2⁵⁶ DES25 sweep ≈ 376 days** — **17 % fewer days (+21 % throughput) than JtR**
and **7 % fewer days than the best previously-realizable kernel** (the
counter-sweep, 405 days). The patcher converts specialization's −7.5 %
executed-LOP3 win from "impossible to compile" into a genuine full-sweep result.

### DES1 / single 16-round DES (store-bound when dumping 64 planes; ALU-bound with in-register match)

- **64-plane output dump ([`gpu_bench_3464.md`](gpu_bench_3464.md)):** writing 64 output planes
  per key (`8 B/key`) pegs the 2080 S at `~421 GB/s` of GDDR6 writes
  (`52.6 GDES/s`, ≈15.9-day floor), so fewer LOP3 cannot move that benchmark.
- **In-register ciphertext match ([`des1_in_register_match.md`](des1_in_register_match.md)):** removing
  the 64-plane store makes DES1 ALU-bound again, where specialization actually
  saves *more* LOP3 than on DES25 (because fixed plaintext + packed Round-1 key
  bits collapse Round 1 and Round 2 as well). Paired with 2-stage Round-15 warp
  early-exit (with Round 16 omitted from the cubin and verified on CPU), an 8×
  hoisted loop, 8-entry banking, and slab-invariant SASS patching
  (`scripts/des1_match_patch.py`), L24 reaches **74.22 GDES/s compute /
  73.46 GDES/s end-to-end** (including serial module turnover, **`11.35 days`**
  for all 2⁵⁶ keys — +39 % over the 15.87-day store-bound floor and +26 % over
  the 1-cubin runtime-offset in-register-match baseline at `57.91 GDES/s`).

## Bottom line

- A deterministic, GPU-verified patcher reproduces every specialized sweep slab
  for the 3464 set byte-for-byte, at ~0.7 ms/slab and zero compiles.
- It does not itself reduce executed LOP3, and no cross-slab computation sharing
  exists under SIMT. Its payoff is making **specialization** (−7.5 % executed
  LOP3/key at the realistic L20 point) usable across the whole keyspace.
- **Realizable full 2⁵⁶ DES25 sweep ≈ 376 days on one 2080 S** (17 % fewer days
  / +21 % throughput vs JtR), the fastest *realizable* figure to date; the
  369-day "spec_L16" number was never realizable (impossible cubin count + a
  padded grid).
- For **DES1**, the patcher cannot help on the store-bound 64-plane dump
  (~15.9 days); once switched to **in-register ciphertext match**
  ([`des1_in_register_match.md`](des1_in_register_match.md)), packed
  Round-1/2 SASS patching + 2-stage Round-15 early-exit + 8× hoisted loop +
  8-entry banking cuts a full 2⁵⁶ DES1 sweep to **11.35 days** (`73.46 GDES/s`
  end-to-end).
