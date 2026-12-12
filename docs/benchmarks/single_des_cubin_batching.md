# Single DES cubin batching on the RTX 2080 Super

The fastest measured rate was **52.16 GDES/s** at L23, equivalent to **15.99 days** for all 2⁵⁶ keys on one RTX 2080 Super. L24 was within 0.2%. L25 and L26 reached roughly the same rate with one kernel per module. L22 benefited more from batching, while module turnover still dominated at L16.

| Depth | Useful batch size | Best measured GDES/s | Projected days |
| --- | ---: | ---: | ---: |
| L16 | 8 | 13.79 | 60.50 |
| L20 | 4–16 | 43.08 | 19.36 |
| L22 | 8 | 51.51 | 16.19 |
| L23 | 4 | 52.16 | 15.99 |
| L24 | 2–16 | 52.05 | 16.02 |
| L25 | 1 | 51.96 | 16.05 |
| L26 | 1 | 51.17 | 16.30 |

The table reports observed peaks across the tested runs. Note that in the
saved 3464-set fixtures (`results/gpu_bench_3464_2080s/sdbank_eager.json` and
`sdbank_lazy.json`), both runs reported `"loading_mode": 2`
(`CU_MODULE_LAZY_LOADING`), so those two files reflect back-to-back runs under
lazy loading rather than a distinct eager-vs-lazy contrast. The L23 peak used
32 entries; four entries were within 0.1% of that peak and improved the
one-entry baseline. The L26 peak used 16 entries and was 0.12% above the
corresponding one-entry rate. At L16, CUDA loaded and executed 256 distinct
entry points from a 12.65 MiB cubin, and module unload alone took about 103 ms.
Eight entries improved the L16 baseline by 36–64% in two runs. At L22, eight
entries gained 3.3–3.4%.

## Measurement and verification

Each entry processes a different slab using the 3552-LOP3 circuit set (an earlier intermediate milestone, since superseded by the shipped 3464 set in `results/cgp_s5s3/assembled.json` — see [`gpu_bench_3464.md`](gpu_bench_3464.md)), salt zero, a fixed zero plaintext, and one complete 16-round DES encryption per key. Compilation used CUDA 12.8.93 for sm_75, and launches used blocks of 128 threads. Each slab covers 32 × 2^L keys. L25 and L26 split the slab across two or four launches, respectively, and reuse a 4 GiB output buffer.

The rates include module load, entry lookup and finalization, execution and synchronization, and module unload. The benchmark uses precompiled images, so a compile or patch step for each new slab would add to the projected time. Zero-plaintext folding changes the SASS layout for some slab values, so immediate-only patching for this variant remains unqualified. The short timing runs used the Windows workstation alongside its CPU jobs.

The driver checked the number of entries in every bank, and sampled output sections matched the table-based DES reference. The recorded samples checked entry points from the start, middle, and end of each bank. For split slabs, checks also covered each launch segment.

## Note on bank scripts

The exploratory store-bound cubin-bank scripts (`single_des_bank_*.py`) used for
this measurement were superseded by the in-register-match + SASS-patching
banking pipeline in [`scripts/des1_match_patch.py`](../../scripts/des1_match_patch.py),
[`scripts/des1_opt_exp.py`](../../scripts/des1_opt_exp.py), and
[`scripts/des1_opt_bench.py`](../../scripts/des1_opt_bench.py) (see
[`des1_in_register_match.md`](des1_in_register_match.md)) and are omitted from
this repository.
