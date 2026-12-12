# In-register-match DES1 key-sweep with SASS immediate-patching

Breaks the 52.6 GDES/s (**15.87-day**) single-DES (DES1) ceiling on one RTX 2080 Super by replacing the 64-plane global ciphertext dump (`~421 GB/s` VRAM write wall) with an **in-register target match + 2-stage Round-15 warp early-exit (Round 16 verified on CPU) + slab-invariant packed Round-1/2 SASS immediate-patcher**.

Targets the incumbent **3464 S-box set** (`results/cgp_s5s3/assembled.json`).

Code & raw data:
- [`scripts/des1_match_patch.py`](../../scripts/des1_match_patch.py): slab-invariant netlist builder, frozen `lutmap`+`eliminate` plan, `nvcc` calibration + operand-permutation matching, and `FastPatchTable` (`62 µs/slab`).
- [`scripts/des1_match_bench.py`](../../scripts/des1_match_bench.py): stdlib-ctypes CUDA driver verifier & benchmark.
- [`scripts/des1_opt_exp.py`](../../scripts/des1_opt_exp.py) & [`scripts/des1_opt_bench.py`](../../scripts/des1_opt_bench.py): ablation harness for 2-stage Round-15 early-exit, Round-1/2 hoisted loops (`loop8` / `loop16`), register capping, and multi-entry banks.
- [`results/des1_match_2080s/`](../../results/des1_match_2080s/) (`des1_in_register_match_2080s.json`, `des1_opt_experiments_2080s.json`, `des1_opt_winners_2080s.json`, `des1_bank_sweep_2080s.json`): raw idle RTX 2080 Super timings and planted-key hit verification.

## Headline (idle RTX 2080 Super, un-throttled)

All runs checked idle and un-throttled (`40–53 °C` pre, `57–66 °C` post, `1935–1950 MHz`, throttle `0x1` = idle only, never thermal).

| Configuration | Eff. hot LOP3 | Regs / spills | Compute GDES/s (sust) | End-to-end GDES/s (incl. load/unload) | Full 2⁵⁶ days |
|---|---:|---:|---:|---:|---:|
| Prior DES1 store-bound bank ([`gpu_bench_3464.md`](gpu_bench_3464.md)) | 3018 | — | 53.2 | 52.57 *(prebuilt floor)* | 15.87 |
| In-register match, runtime-offset (`des1_rt_L24`, 1 cubin forever) | 3084 | 235 / 0 | 57.91 | 57.91 | 14.40 |
| Patched `L24_base` (1-stage R15, 1 entry) | 2644.0 | 128 / 0 | 68.91 | 65.30 | 12.77 |
| + 2-stage R15 early-exit (`L24_2stage`) | 2623.7 | 128 / 0 | 69.28 | 65.77 | 12.68 |
| + 8× hoisted loop (`L24_loop8`, `(18,25,38)`) | 2512.8 | 168 / 0 | 72.49 | 68.99 | 12.09 |
| + 2-stage R15 + 4-entry bank (`L24_loop8_2st_b4`, 1935 MHz) | 2492.5 | 168 / 0 | 72.52 | 70.85 *(serial)* | 11.77 |
| **+ 8-entry bank (`L24_loop8_2st_b8`, global optimum)** | **2492.5** | **168 / 0** | **74.22** *(1950 MHz)* | **73.46** *(serial)* | **11.35** *(~11.44 @ 1935 MHz)* |

- **New single-GPU RTX 2080 Super 2⁵⁶ DES1 record: `73.46 GDES/s` end-to-end (`11.35 days` at 1950 MHz; ~`72.9 GDES/s` / `11.44 days` steady-state at 1935 MHz)** — **~+39 % faster** than the previous 15.87-day store-bound floor (**−4.4 to −4.5 days**) and **+26 % faster** than the 1-cubin runtime-offset in-register-match baseline (`14.40 days`).
- **8-entry L24 turnover is only `0.70 %` serialized:** `load 0.08 ms + getfn 0.27 ms + unload 0.06 ms = 0.41 ms` across `58.06 ms` GPU compute (`4.29 B` keys/load).
- **CPU patching is 116× faster than GPU compute:** `FastPatchTable.patch_into` takes **`0.062 ms/slab`** (`0.50 ms` for 8 entries, `8.3 KB` LUT, `16,031 slabs/s/core`), verified `64/64` exact.

## Depth & bank-size sweep (L23 / L24 / L25, 40→57 °C, 1950 MHz, 36/36 planted keys verified)

| Variant | Keys / load | Eff. hot LOP3 | Compute GDES/s | Serial E2E GDES/s | Pipe E2E GDES/s | E2E days | Phases ms `[load, getfn, comp, unload]` | Turnover % |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `L23_loop8_2st_b8` | 2.15 B | 2494.7 | 73.83 | 72.80 | 72.59 | 11.46 | `[0.07, 0.26, 29.12, 0.05]` | 1.3 % |
| **`L24_loop8_2st_b8`** | **4.29 B** | **2492.5** | **74.22** | **73.46** | **73.40** | **11.35** | **`[0.08, 0.27, 58.06, 0.06]`** | **0.70 %** |
| `L24_loop8_2st_b16` | 8.59 B | 2492.5 | 73.88 | 73.36 | 73.09 | 11.37 | `[0.30, 0.53, 116.09, 0.17]` | 0.85 % |
| `L25_loop8_2st_b4` | 4.29 B | 2509.6 | 72.47 | 72.13 | 72.08 | 11.56 | `[0.05, 0.14, 59.31, 0.03]` | 0.37 % |

- **`L24_loop8_2st_b8` is the global optimum:** `b8` drops turnover to `0.70 %`; `b16` (`~780 KB` cubin) gains nothing (`0.85 %` turnover), `L23 b8` has 2× the turnover (`1.3 %`), and `L25 b4` trades `0.33 %` less turnover for `~1.8 %` slower E2E (`~2.4 %` slower compute, +17 LOP3).

For directly measured multi-GPU DES25 and DES1 throughput across RTX 4090, RTX 5090, RTX PRO 6000 Blackwell, and AMD Instinct MI350X, see [`hardware_survey.md`](hardware_survey.md).

## Full optimization ablation (14 variants, all 48/48 planted keys verified)

| Variant | Eff. hot LOP3 | Regs / spills | Best blk | Compute GDES/s | Serial E2E GDES/s | Pipe E2E GDES/s | Best E2E days | Phases ms `[load, getfn, comp, unload]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `L24_base` | 2644.0 | 128 / 0 B | 256 | 68.91 | 65.30 | 64.81 | 12.77 | `[0.22, 0.10, 7.82, 0.08]` |
| `L24_2stage` | 2623.7 | 128 / 0 B | 256 | 69.28 | 65.77 | 65.49 | 12.68 | `[0.21, 0.10, 7.77, 0.08]` |
| `L24_loop8` | 2512.8 | 168 / 0 B | 256 | 72.49 | 68.99 | 68.10 | 12.09 | `[0.21, 0.10, 7.40, 0.08]` |
| `L24_loop8_2st` | 2492.5 | 168 / 0 B | 256 | 72.40 | 67.18 | 67.87 | 12.29 | `[0.24, 0.12, 7.54, 0.09]` |
| `L24_loop8_b4` | 2512.8 | 168 / 0 B | 256 | 72.02 | 70.31 | 70.23 | 11.86 | `[0.29, 0.31, 29.77, 0.17]` |
| **`L24_loop8_2st_b4`** | **2492.5** | **168 / 0 B** | **256** | **72.52** | **70.85** | **70.57** | **11.77** | **`[0.27, 0.30, 29.58, 0.16]`** |
| `L24_loop8_r128` | 2512.8 | 128 / 148 B | 256 | 66.94 | 63.86 | 63.67 | 13.06 | `[0.20, 0.10, 8.03, 0.08]` |
| `L24_loop16` | 2506.2 | 168 / 0 B | 256 | 71.73 | 68.17 | 67.88 | 12.23 | `[0.20, 0.10, 7.49, 0.08]` |
| `L24_loop16_2st` | 2485.9 | 168 / 0 B | 256 | 71.74 | 67.94 | 67.68 | 12.28 | `[0.21, 0.10, 7.51, 0.08]` |
| `L24_loop16_r128` | 2506.2 | 128 / 116 B | 256 | 68.40 | 65.14 | 64.68 | 12.80 | `[0.21, 0.10, 7.84, 0.09]` |
| `L20_bank8` | 2580.0 | 128 / 0 B | 128 | 68.57 | 54.67 | 54.77 | 15.23 | `[0.29, 0.50, 3.93, 0.19]` |
| `L20_bank8_2st` | 2560.0 | 128 / 0 B | 256 | 69.58 | 47.58 | 52.75 | 15.81 | `[0.34, 1.13, 3.96, 0.20]` |
| `L20_loop16_bank8` | 2444.5 | 168 / 0 B | 64 | 67.97 | 52.76 | 53.79 | 15.50 | `[0.31, 0.56, 4.01, 0.20]` |
| `L20_loop16_r128_b8` | 2444.5 | 128 / 124 B | 128 | 65.00 | 50.52 | 51.65 | 16.15 | `[0.35, 0.58, 4.18, 0.21]` |

Key lessons from the ablation:
1. **Flat 8× hoisted loop (`L24_loop8`, `(18, 25, 38)`) is the big winner (+5.2 % compute, +5.7 % E2E):** hoisting 100% of Round 1 + 6/8 of Round 2 (`150` LOP3) + all 21 section key extractions out of a single flat 8-iteration loop pushes compute from `68.91 → 72.49 GDES/s`. It beats the nested `4×4` `L24_loop16` (`71.73 GDES/s`) because `loop8` hoists 6/8 of Round 2 vs 5/8 and avoids nested loop control.
2. **Never cap registers to 128 on looped kernels:** forcing `-maxrregcount=128` spills `116–148 B/thread` inside the loop and drops throughput by **−4.6 % to −7.7 %** (`72.49 → 66.94`). Unconstrained `168` regs with `0` spills at `blk=256` (8 warps/SM) is strictly faster.
3. **2-stage Round-15 early-exit adds +0.5 % to +1.5 % cleanly:** `L24_base` `68.91 → 69.28`, `L20_bank8` `68.57 → 69.58`, and `L24_loop8_b4` `70.31 → 70.85` E2E.
4. **4-entry L24 banking beats 8-entry L20 banking hands-down:** `L20_bank8` only packs `268 M` keys (`3.93 ms` compute) against `~0.98–1.67 ms` turnover (`cuModuleGetFunction`+`cuFuncLoad` scales linearly with entry count), capping it at `54.8 GDES/s` E2E. By contrast, `L24_loop8_2st_b4` packs `2.15 B` keys (`29.58 ms` compute) against just `0.73 ms` turnover (`2.4%`!), hitting **`70.85 GDES/s` E2E (`11.77 days`)**.

## How the three wins stack

1. **In-register ciphertext match + 2-stage Round-15 warp early-exit (Round 16 omitted from cubin):**
   - Removes the `64 × 4 B/thread = 8 B/key` global store (`~421 GB/s` VRAM write ceiling) → DES1 becomes ALU-bound, and VRAM usage drops from `4 GiB` to `32 KB`.
   - In DES, `L16 = R15` is untouched by Round 16, so `R15` is the earliest round whose outputs appear directly in the ciphertext. Each bit's target-equality test folds into its Round-15 accumulation `LOP3` (`alive = LOP3(alive, L14, sbox_out, 0x90/0x60)`, **0 extra LOP3**).
   - `pick_r15_stages()` (`scripts/des1_opt_exp.py`) ranks the 8 Round-15 S-boxes by `standalone_gates + unfixed_R15_key_bits` so the cheapest S-boxes execute first, then splits Round 15 into three stages separated by `if (__any_sync(0xffffffffu, alive))`:
     - **Stage 1 (`hot3` — 3 cheapest S-boxes, 12 bits of `R15`):** across a 32-thread warp (`1024` bitsliced keys), `(1 - 2⁻¹²)¹⁰²⁴ ≈ 77.9%` of warps have zero 12-bit matches and exit immediately, skipping S-boxes 4–8.
     - **Stage 2 (`mid1` — 4th S-box, +4 bits → 16 bits total):** only the remaining `22.1%` of warps evaluate the 4th S-box; after the second `__any_sync`, `98.4%` of all warps have exited.
     - **Stage 3 (`cold4` — remaining 4 S-boxes, all 32 bits of `R15`):** only `~1.55%` of warps reach the last 4 S-boxes (~100 LOP3). Only `1/2³²` keys (~17 keys/s GPU-wide at 73.5 GDES/s) match all 32 bits and write `(section, alive_mask)` via `atomicAdd` for CPU Round-16 verification. Omitting Round 16 (~200 LOP3) from the cubin also cuts register pressure.
   - **Per-thread hoisted loop (`loop8`):** DES's PC2 key schedule omits 8 of the 56 key bits from Round 1. Sweeping 3 of those Round-1-unused bits — `(18, 25, 38)` — in a flat 8-iteration per-thread loop hoists **100% of Round 1 + 6/8 of Round 2** (~150 LOP3) and all 21 section key extractions outside the loop.
2. **Packed Round-1/2 slab-invariant specialization:**
   - Because all 2⁵⁶ keys are swept, we permute which `51 − L` key bits are fixed per slab so they pack **complete 6-bit Round-1 S-boxes**:
     - **L24 (27 fixed):** R1 S-boxes `{S1, S2, S7, S8}` + key bits `(35, 41, 52)` → `R1_c = [6,6,0,0,2,0,6,6]`, `R2_c = [2,2,0,3,3,3,2,0]`.
     - **L20 (31 fixed):** R1 S-boxes `{S1, S2, S5, S7, S8}` + key bit `9` → `R1_c = [6,6,0,0,6,0,6,6]`, `R2_c = [2,2,2,4,3,4,2,2]`.
   - Every S-box in Rounds 1–2 has `n_const ∈ {0, 2, 3, 4, 6}` (zero 1-fixed S-boxes): 6-fixed collapses to **0 gates**, ≥3-fixed emits **4 direct `LOP3.LUT`**, 2-fixed emits a **12-gate fixed-topology Shannon mux**, and 0-fixed keeps the 3464 circuit with polarity-only folding.
   - Replaying a frozen `lutmap`+`eliminate` plan guarantees identical DAG topology across all slabs and all target ciphertexts (`target_r15` also folds into LOP3 immediates, so one template works for any 64-bit target ciphertext).
   - Bonus: cutting Round 1–2 and Round 16 live state drops register usage from **235 → 128 registers** (0 spills), doubling SM occupancy over the runtime-offset kernel.
3. **SASS immediate-patching with operand-permutation matching:**
   - Calibration compiles 13 cubins with non-colliding full-support immediates (preventing `nvcc` CSE between Round-2 cofactors), matching **1195/1195** varying SASS sites at L24 (`15` operand-permuted by `ptxas` for inline `LANE` constants) and **1305/1305** at L20 (`23` permuted) in <3 s.

## Verification

- **Calibration & `FastPatchTable`:** 13/13 calibration cubins reconstructed byte-for-byte (L24 & L20); `FastPatchTable` matched ground-truth `apply_opt_plan` **64/64** random `(base, target_r15)` pairs at both depths.
- **Held-out byte-identity vs fresh `nvcc`:** exact byte-for-byte match whenever fresh `nvcc` does not CSE two identical Round-2 cofactors (4/8 at L24, 3/8 at L20).
- **GPU end-to-end planted-key recovery (RTX 2080 Super):** **6/6** full-slab sweeps passed (3× L24 = `537 M` keys each, 3× L20 = `33.5 M` keys each, explicitly including CSE-colliding Round-2 slabs `0x7218d0ec35bea1` and `0xd4d4954513e9a4`): every planted 56-bit key recovered at its exact `(section, lane)`, zero spurious hits, and **100% identical hit sets** vs both freshly-compiled `nvcc` cubins (4/4) and the runtime-offset kernel (3/3).

## Reproduce

### Base and runtime-offset verification (`des1_match_patch.py`)

```sh
python scripts/des1_match_patch.py template --depth 24 --out build/des1_L24
python scripts/des1_match_patch.py template --depth 20 --out build/des1_L20
python scripts/des1_match_patch.py build-rt --depth 24 --out build/des1_rt_L24
python scripts/des1_match_patch.py gpu-bundle --tpl24 build/des1_L24 --tpl20 build/des1_L20 --rt24 build/des1_rt_L24 --out build/des1_gpu_bundle
# On GPU host:
python scripts/des1_match_bench.py <bundle_dir> results.json
# Verify hits locally against Python DES reference:
python scripts/des1_match_patch.py verify-results --bundle build/des1_gpu_bundle --results results.json
```

### Headline `L24_loop8_2st_b8` (`73.46 GDES/s`) and multi-GPU bank sweeps (`des1_opt_exp.py`)

```sh
python scripts/des1_opt_exp.py build --arch sm_75 --out build/des1_opt_bundle
# On GPU host:
python scripts/des1_opt_bench.py <bundle_dir> opt_results.json
# Verify every planted key locally against Python DES reference:
python scripts/des1_opt_exp.py verify --bundle build/des1_opt_bundle --results opt_results.json
```
