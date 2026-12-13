# `results/`

Saved circuit sets, test fixtures, and measured RTX 2080 Super GPU benchmark
data, organized by group. For the full curated collection of 1,489 unique
verified S-box circuits, see [`../circuits/`](../circuits/README.md).

## Circuit sets

| Directory | Description |
| --- | --- |
| [`cgp_s5s3/`](cgp_s5s3/assembled.json) | **Headline assembled 8-S-box set** (`assembled.json`): 158 standalone LUTs `[23, 18, 20, 15, 21, 22, 21, 18]`, whole-iteration score `[3464, 175, 207]` (LOP3, peak live, depth). |
| [`sat_baseline/`](sat_baseline/) | Very early, low-compute SAT window-resynthesis pass (`s1_acc.json`–`s8_acc.json`) on the published 177-gate Sovyn Y. (2024) circuits — same 177 standalone gates, with 3 newly fusable outputs (S1, S3, S8) lowering whole-iteration LOP3 from 3856 to 3832; kept as seed/test fixtures. |

## GPU benchmarks (RTX 2080 Super)

For a side-by-side comparison of all five benchmark types and how they differ,
see [`docs/benchmarks/`](../docs/benchmarks/README.md).

### `gpu_bench_3464_2080s/` — DES25 & single-DES dump benchmarks ([`docs/benchmarks/gpu_bench_3464.md`](../docs/benchmarks/gpu_bench_3464.md))

| File | Description |
| --- | --- |
| [`gpu_bench_3464_2080s/gpu_3464.json`](gpu_bench_3464_2080s/gpu_3464.json) | Sustained bitsliced DES25 (`crypt`) throughput of the 3464 set vs baseline. |
| [`gpu_bench_3464_2080s/sweep_3464.json`](gpu_bench_3464_2080s/sweep_3464.json) | On-device key counter-sweep kernel measurements. |
| [`gpu_bench_3464_2080s/spec_3464.json`](gpu_bench_3464_2080s/spec_3464.json) | Fixed-bit specialized kernel measurements (partial sweep). |
| [`gpu_bench_3464_2080s/sdbank_eager.json`](gpu_bench_3464_2080s/sdbank_eager.json), [`sdbank_lazy.json`](gpu_bench_3464_2080s/sdbank_lazy.json) | Single-DES multi-entry cubin bank timings (global ciphertext dump, memory-bound; both fixtures recorded `"loading_mode": 2`, i.e., `CU_MODULE_LAZY_LOADING`). |

### `des1_match_2080s/` — Single-DES in-register match & optimization sweeps ([`docs/benchmarks/des1_in_register_match.md`](../docs/benchmarks/des1_in_register_match.md))

| File | Description |
| --- | --- |
| [`des1_match_2080s/des1_in_register_match_2080s.json`](des1_match_2080s/des1_in_register_match_2080s.json) | Register-resident ciphertext-match benchmark (eliminating per-key global stores). |
| [`des1_match_2080s/des1_opt_experiments_2080s.json`](des1_match_2080s/des1_opt_experiments_2080s.json) | Ablation runs (two-stage Round-15 early-exit, Round-1/2 hoisted loops, register caps). |
| [`des1_match_2080s/des1_opt_winners_2080s.json`](des1_match_2080s/des1_opt_winners_2080s.json) | Best single-DES kernel configurations from the ablation sweep. |
| [`des1_match_2080s/des1_bank_sweep_2080s.json`](des1_match_2080s/des1_bank_sweep_2080s.json) | Multi-entry bank size sweep for the in-register match kernel. |

## GPU benchmarks (RTX 4090, RTX 5090, RTX PRO 6000)

### `des1_match_multigpu/` — `L24_loop8_2st` single-DES on Ada and Blackwell ([`docs/benchmarks/hardware_survey.md`](../docs/benchmarks/hardware_survey.md))

Sanitized per-GPU summaries for the same 3464 kernel family, with bank sizes
`b1`/`b4`/`b8`/`b16`. Each file holds planted-key verification, registers and
spills, per-block compute, serial and pipelined end-to-end rates, full 2⁵⁶ sweep
days, and clock, power and temperature telemetry.

| File | Description |
| --- | --- |
| [`des1_match_multigpu/des1_l24_loop8_2st_rtx4090.json`](des1_match_multigpu/des1_l24_loop8_2st_rtx4090.json) | RTX 4090 (`sm_89`): 252.85 GDES/s E2E (3.30 d). Host thermal-limited at a median 2520 MHz. |
| [`des1_match_multigpu/des1_l24_loop8_2st_rtx4090_run2.json`](des1_match_multigpu/des1_l24_loop8_2st_rtx4090_run2.json) | Second RTX 4090 node, throttled harder (median 2265 MHz): 229.14 GDES/s (3.64 d). |
| [`des1_match_multigpu/des1_l24_loop8_2st_rtx5090.json`](des1_match_multigpu/des1_l24_loop8_2st_rtx5090.json) | RTX 5090 (`sm_120`): 388.58 GDES/s E2E (2.15 d, `b16`). |
| [`des1_match_multigpu/des1_l24_loop8_2st_rtxpro6000.json`](des1_match_multigpu/des1_l24_loop8_2st_rtxpro6000.json) | RTX PRO 6000 Blackwell Workstation Edition (`sm_120`): 409.83 GDES/s E2E (2.04 d, `b4`). |
