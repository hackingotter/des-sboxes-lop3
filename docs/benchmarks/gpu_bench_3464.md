# RTX 2080 Super benchmark of the 3464 S-box set

Full benchmark of the incumbent `results/cgp_s5s3/assembled.json` set
(total 3464, 158 S-box gates, 10.17% below JtR's 3856/177) on the Windows
RTX 2080 Super, covering the generic whole-iteration kernel, the counter-sweep
kernel, the specialized fixed-bit kernels, and the single-DES bank kernel used
for the full-keyspace estimate.

All kernels were built locally (docker `desboxes-cuda`, CUDA 12.8, `sm_75`) and
run on the idle, un-throttled GPU (pre-check 40 °C / idle; warmest mid-run
56 °C, throttle flag `0x1` = idle only, never thermal). Every kernel's output
was verified: generic jtr and cgp3464 produce identical DES digests; spec/plain
digests match at each depth; the single-DES banks matched the Python DES
reference on 72 sampled sections in both loading modes.

Raw JSON: [results/gpu_bench_3464_2080s/](../../results/gpu_bench_3464_2080s/)
(`gpu_3464.json`, `sweep_3464.json`, `spec_3464.json`, `sdbank_eager.json`,
`sdbank_lazy.json`).

## Single-DES bank kernel (ciphertext-dumping; memory-bound)

Each **cubin bank** packs multiple specialized slab entry points ("batch" =
slabs per cubin) into one CUDA module so `cuModuleLoad`/`cuModuleUnload`
overhead is amortized across several slabs rather than paid once per slab.
Writing all 64 output bitplanes per key gives **52.57 GDES/s (≈ 15.9 days for
2⁵⁶ keys on one RTX 2080 Super)** with the 3464 set.

Measured single-DES rate (single 16-round DES per key, salt 0, including module
load / lookup / launch / sync / unload per slab):

| Depth | Best batch | GDES/s (eager) | Projected 2⁵⁶ days |
| --- | ---: | ---: | ---: |
| L26 | 1 | **52.57** | **15.87** |
| L25 | 2 | 52.54 | 15.87 |
| L24 | 16 | 52.16 | 15.99 |
| L16 | 8 | 15.76 | 52.90 |

This slightly beats the earlier measurement of the 3552-era set
(52.16 GDES/s, 15.99 days — see [single_des_cubin_batching.md](single_des_cubin_batching.md)).

**This kernel is bound by memory write bandwidth, not by the ALU.** Each thread writes all 64
output planes to global memory (64 × `st.global.u32` per thread, 32 keys per
thread = 8 B/key). At 52.2–52.6 GDES/s that is **417–421 GB/s**, or 84–85 % of the
2080 S's 496 GB/s GDDR6 peak, which is right at the practical write ceiling. The
rate is flat across L24/L25/L26 even though their gate counts differ
(3018 / 3038 / 3053 LOP3). It also barely moved when the set went from 3552 to
3464 (−2.48 % gates; −10.17 % vs JtR's 3856). Gate count, specialization and the SASS patcher therefore
cannot show up in this number. A real key search never writes every ciphertext.
It compares in registers against the target and writes out only hits, which
removes this wall and makes DES1 ALU-bound like DES25. So **15.9 days measures
"compute and store every ciphertext"**, not an ALU-bound key search. Replacing
the global store with an in-register target match breaks this ceiling and
reaches **73.5 GDES/s (11.35 days)** — see
[`des1_in_register_match.md`](des1_in_register_match.md).

L20/L22/L23 PTX could not be generated for this set
(a `KeyError` in `lutmap.eliminate` on the specialized netlist at those depths —
build-time only; L16/24/25/26 are unaffected and L24 is within 0.2 % of the
L22–L23 peak, so the estimate is unaffected).

### Note on prebuilt specialized images

The bank kernels are *specialized*: each fixes the top `51 − L` key bits as
compile-time constants, so a genuine full sweep needs one distinct cubin per
value of those bits:

| Kernel | Fixed bits | Cubins for a full 2⁵⁶ sweep |
| --- | ---: | ---: |
| L24 | 27 | 2²⁷ ≈ 134 million |
| L20 | 31 | 2³¹ ≈ 2.1 billion |
| L16 | 35 | 2³⁵ ≈ 34 billion |

Compiling that many cubins is impractical, so the 15.9-day figure assumes
the slab images already exist (without recompilation). For a practical full
2⁵⁶ single-DES sweep without per-slab recompilation, see the SASS-patched
in-register-match kernel in [`des1_in_register_match.md`](des1_in_register_match.md)
(**73.5 GDES/s**, **11.35 days**).

## Generic whole-iteration kernel (DES25 bitsliced, the project metric)

gws = 1 048 320, 12 rounds + 60 s sustained, WGS 128:

| Set | Peak Mc/s | Sustained Mc/s | vs JtR (sust) | LOP3 | regs |
| --- | ---: | ---: | ---: | ---: | ---: |
| **cgp3464** | 2040.7 | **1989.8** | **+8.7 %** | 3464 | 240 |
| jtr | 1848.3 | 1830.0 | — | 3856 | 247 |

Identical digests confirm cgp3464 computes correct DES. The +8.7 % sustained
(+10.4 % peak) tracks the 10.2 % LOP3 cut, as expected for an ALU-bound kernel.

## Counter-sweep kernel (on-device key generation, per-slab benchmark)

gws = 4 194 304 (2²²), 8 rounds + 45 s sustained:

| Kernel | Peak Mc/s | Sustained Mc/s | vs loaded | LOP3 |
| --- | ---: | ---: | ---: | ---: |
| sweep_L16 | 2076.9 | **2057.3** | +2.9 % | 3429 |
| sweep_L20 | 2057.5 | 2038.1 | +2.0 % | 3440 |
| sweep_L22 | 2056.5 | 2039.3 | +2.0 % | 3444 |
| sweep_L24 | 2056.0 | 2039.2 | +2.0 % | 3448 |
| loaded (baseline) | 2010.7 | 1998.6 | — | 3464 |

The sweep kernel skips global key loads and folds key-counter bits for +2.9 %
over loading keys from memory (net vs JtR generic: **+12.4 %**). Note that the
shipped [`scripts/sweep_kernel.py`](../../scripts/sweep_kernel.py) bakes `BASE`
as a compile-time constant for this single-slab timing; a full-keyspace
single-cubin deployment would pass the slab base as a runtime kernel argument
(as demonstrated for single-DES by `des1_rt_L24` in
[`des1_in_register_match.md`](des1_in_register_match.md)).

## Specialized fixed-bit kernels (targeted partial sweeps only)

gws = 4 194 304, 5 rounds + 25 s sustained. `spec` re-eliminates after baking
the constants; `plain` lets the compiler fold them. spec/plain digests match at
each L (specialization is correct).

| Kernel | Fixed bits | Peak Mc/s | Sustained Mc/s | LOP3 | vs loaded |
| --- | ---: | ---: | ---: | ---: | ---: |
| spec_L16 | 35 | 2280.4 | **2260.1** | 3131 | +13.2 % |
| spec_L20 | 31 | 2238.0 | 2218.6 | 3181 | +11.1 % |
| spec_L24 | 27 | 2199.2 | 2181.5 | 3227 | +9.2 % |
| plain_L16 | 35 | 2072.4 | 2057.9 | 3429 | +3.0 % |
| plain_L24 | 27 | 2058.3 | 2037.2 | 3448 | +2.0 % |
| loaded | — | 2010.4 | 1996.9 | 3464 | — |

Re-elimination recovers ~220–300 LOP3 over plain compiler folding. spec_L16 is
+23.5 % over JtR generic, but needs 2³⁵ cubins for a full sweep (see table
above), so this gain is only realizable for a **targeted partial sweep** over a
known key prefix, not a brute-force 2⁵⁶ sweep.

## DES25 / crypt(3) full-keyspace figures (for the JtR bench unit)

If the "sweep" unit is the crypt(3) password hash (1 crypt = 25 DES, the JtR
benchmark unit) rather than single DES:

| Kernel | Sustained Mc/s | 2⁵⁶ crypts (days) |
| --- | ---: | ---: |
| jtr generic | 1830.0 | 455.7 |
| cgp3464 generic | 1989.8 | 419.1 |
| cgp3464 sweep_L16 | 2057.3 | 405.4 |
| cgp3464 spec_L16 | 2260.1 | 369.0 |

## Bottom line

- **Store-every-ciphertext single-DES bank kernel: ≈ 15.9 days on one RTX 2080
  Super.** That kernel is capped by memory write bandwidth at about 420 GB/s;
  replacing the global store with an in-register target match breaks that wall
  and reaches **73.5 GDES/s (11.35 days)** — see
  [`des1_in_register_match.md`](des1_in_register_match.md).
- The 3464 set runs the bitsliced DES25 kernel **8.7 % faster than JtR**
  sustained; with the counter-sweep kernel the margin is **+12.4 %**, with
  realizable L20 specialization via the SASS patcher **+21.2 %** (2218.6 Mc/s;
  see [`sass_sweep_patcher.md`](sass_sweep_patcher.md)), and on a padded L16
  grid **+23.5 %** (2260.1 Mc/s, partial sweeps only).
- The 2080 S is ALU-bound for DES25 (stores ≈ 16 GB/s, 3 % of the ceiling, so
  gate count sets the rate) but write-bandwidth-bound for the ciphertext-dumping
  single-DES bank kernel (≈ 420 GB/s, where gate count barely helps).
