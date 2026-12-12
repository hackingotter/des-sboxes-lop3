# GPU Benchmark Types Overview

This project measures the 158-gate / 3464-LOP3 S-box set (`results/cgp_s5s3/assembled.json`)
across five distinct GPU kernel benchmarks on an RTX 2080 Super (`sm_75`). They
differ along three axes: **workload** (25-iteration `crypt(3)` DES25 vs. single
16-round DES1), **key schedule** (generic memory-loaded keys vs. on-device
counter sweep vs. fixed-bit specialization / SASS patching), and **output path**
(writing all ciphertexts to VRAM vs. matching a target ciphertext in registers).

## Side-by-side comparison

| Benchmark type | Workload | Key handling | Output path | Bottleneck | Full 2⁵⁶ sweep? | RTX 2080 Super (3464 set) | Data & write-up |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| **1. Generic DES25** | 25 DES rounds×16 (`crypt`) | Loaded from global memory | Writes hashes | ALU (`LOP3`) | Yes (arbitrary keys) | **1989.8 Mc/s** (+8.7% vs JtR) | [`gpu_3464.json`](../../results/gpu_bench_3464_2080s/gpu_3464.json) · [`gpu_bench_3464.md`](gpu_bench_3464.md) |
| **2. Counter-sweep DES25** | 25 DES rounds×16 (`crypt`) | Generated on-device from a counter | Writes hashes | ALU (`LOP3`) | Per-slab benchmark (`BASE` constant; runtime-base 1-cubin feasible) | **2057.3 Mc/s** (+12.4% vs JtR) | [`sweep_3464.json`](../../results/gpu_bench_3464_2080s/sweep_3464.json) · [`gpu_bench_3464.md`](gpu_bench_3464.md) |
| **3. Specialized fixed-bit DES25** | 25 DES rounds×16 (`crypt`) | Top key bits constant-folded across all rounds | Writes hashes | ALU (`LOP3`) | Yes at L20 via SASS patcher (`spec_L16` grid is padded) | **2218.6 Mc/s** (`spec_L20`, +21.2%; `spec_L16` 2260.1 padded) | [`spec_3464.json`](../../results/gpu_bench_3464_2080s/spec_3464.json) · [`sass_sweep_patcher.md`](sass_sweep_patcher.md) |
| **4. Single-DES cubin bank (dump)** | 1× 16-round DES (`DES1`) | Fixed-bit specialized slab banks | Writes all 64 bitplanes to VRAM | **VRAM write bandwidth** (~85% of 496 GB/s) | Prebuilt slabs only (immediate patching unqualified) | **52.57 GDES/s** (15.87 days / 2⁵⁶) | [`sdbank_*.json`](../../results/gpu_bench_3464_2080s/) · [`single_des_cubin_batching.md`](single_des_cubin_batching.md) |
| **5. Single-DES in-register match** | 1× 16-round DES (`DES1`) | Slab-invariant Round 1–2 SASS immediate-patching + hoisted loop | Target match in registers + 2-stage Round-15 warp early-exit (Round 16 verified on CPU) | ALU (`LOP3`) | Yes (62 µs/slab patch, no recompile) | **73.5 GDES/s** (11.35 days / 2⁵⁶) | [`des1_match_2080s/`](../../results/des1_match_2080s/) · [`des1_in_register_match.md`](des1_in_register_match.md) |

## Key takeaways

- **Apples-to-apples S-box metric:** **Generic DES25 (#1)** is the cleanest measure of S-box circuit quality alone (same kernel structure, arbitrary keys, ALU-bound), where the 10.2% LOP3 reduction translates directly to **+8.7% sustained throughput**.
- **Why #4 ignores gate count:** Dumping all 64 output planes per key (8 B/key) hits the RTX 2080 Super's GDDR6 write ceiling (~421 GB/s), masking S-box and specialization savings.
- **Why #5 breaks that ceiling:** Replacing global ciphertext stores with an in-register target match + warp early-exit makes single-DES ALU-bound again, jumping from **52.6 → 73.5 GDES/s**, while SASS immediate-patching lets one template cubin sweep the entire 2⁵⁶ keyspace without recompiling.

## Suggested reading order

1. **[`gpu_bench_3464.md`](gpu_bench_3464.md)** — Apples-to-apples DES25 benchmarks of the 3464 set vs. JtR, plus the discovery that ciphertext-dumping single-DES hits the ~420 GB/s GDDR6 write ceiling.
2. **[`single_des_cubin_batching.md`](single_des_cubin_batching.md)** — Cubin banking (packing multiple slabs per module to amortize `cuModuleLoad`/`cuModuleUnload` overhead).
3. **[`sass_sweep_patcher.md`](sass_sweep_patcher.md)** — Patching LOP3 immediate bytes in a single template cubin to eliminate per-slab recompilation, making DES25 `spec_L20` (`2218.6 Mc/s`, ≈376 days) a realizable full-2⁵⁶ sweep.
4. **[`des1_in_register_match.md`](des1_in_register_match.md)** — Single-DES culmination combining banking, Round-1/2 SASS immediate-patching, hoisted loops, and in-register matching with 2-stage Round-15 warp early-exit (**73.5 GDES/s**, **11.35 days**).
5. **[`hardware_survey.md`](hardware_survey.md)** — Measured multi-GPU DES25 & DES1 results across RTX 2080 Super, RTX 4090, RTX 5090, RTX PRO 6000 Blackwell, and AMD Instinct MI350X.
