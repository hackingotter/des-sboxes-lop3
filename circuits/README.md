# DES S-box LOP3 Circuit Collection

This directory contains **1,489 unique, compacted, exhaustively verified**
3-input-LUT (`LOP3.LUT` / `VPTERNLOG` / `V_BITOP3_B32`) circuits across all
eight DES S-boxes (`s1.jsonl`–`s8.jsonl`), plus a machine-readable index in
[`manifest.json`](manifest.json).

## Inclusion criteria

Every circuit discovered during our CGP, BSL64, SAT/resynthesis, and topology
searches was compacted (dead gates removed, node indices normalized),
exhaustively verified against all 64 rows of its DES S-box truth table, and
deduplicated. Verbatim John the Ripper baseline circuits (including gate-order
permutations) are excluded.

We include:
1. Every unique verified circuit with standalone `luts <= JtR` for that S-box.
2. Every Pareto-optimal circuit on `(luts, acc_ops, key_ops, peak_live, depth)`
   even when `luts > JtR` (capturing minimum-depth and minimum-register-pressure
   circuits).

## Summary

| S-box | Circuits | Pareto | Min `luts` (JtR) | Min `acc_ops` (JtR) | Min `key_ops` | Min `peak_live` | Min `depth` | File |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S1 | 117 | 8 | 22 (23) | 25 (27) | 31 | 11 | 5 | [`s1.jsonl`](s1.jsonl) |
| S2 | 199 | 16 | 18 (22) | 21 (26) | 27 | 10 | 5 | [`s2.jsonl`](s2.jsonl) |
| S3 | 242 | 24 | 20 (24) | 23 (28) | 29 | 10 | 6 | [`s3.jsonl`](s3.jsonl) |
| S4 | 403 | 18 | 15 (17) | 17 (21) | 23 | 8 | 5 | [`s4.jsonl`](s4.jsonl) |
| S5 | 137 | 11 | 21 (23) | 24 (27) | 30 | 11 | 7 | [`s5.jsonl`](s5.jsonl) |
| S6 | 89 | 9 | 21 (22) | 24 (26) | 30 | 12 | 6 | [`s6.jsonl`](s6.jsonl) |
| S7 | 123 | 11 | 21 (23) | 23 (27) | 29 | 12 | 6 | [`s7.jsonl`](s7.jsonl) |
| S8 | 179 | 9 | 18 (23) | 21 (27) | 27 | 9 | 6 | [`s8.jsonl`](s8.jsonl) |
| **Total** | **1,489** | **106** | **156 (177)** | **178 (209)** | **226** | — | — | [`manifest.json`](manifest.json) |

> **Standalone vs. in-context optimum:** The standalone gate-count minimums sum
> to **156 LUTs** (including 22-gate S1 and 21-gate S6 circuits), whereas the
> headline full-DES set in [`results/cgp_s5s3/assembled.json`](../results/cgp_s5s3/assembled.json)
> uses **158 standalone LUTs** (23-gate S1 and 22-gate S6). Both combinations
> tie at **3464** whole-iteration LOP3 (the 23-gate S1 and 22-gate S6 each fuse
> two additional output XORs relative to their 22-/21-gate alternatives,
> keeping `ctx = 2 * gates - fused` equal at 44 and 42), but the 158-LUT
> set wins on peak live registers (**175** vs. **181**, `[3464, 175, 207]` vs.
> `[3464, 181, 197]`). Depending on your target (standalone S-box,
> register-constrained GPU, low-latency FPGA/SIMD, or CGP seeding), different
> circuits in this collection will be optimal.

## Record format

Each line of `sN.jsonl` is one JSON object sorted by
`(acc_ops, luts, key_ops, peak_live, depth)`:

- `id`: stable identifier (`s1-0001`, …)
- `sbox`: 1-based DES S-box index (`1`–`8`)
- `luts`: standalone 3-input LUT count
- `acc_ops`: LUTs including the 4 output XOR accumulations (`out_k ^= x_k`), minus fusable outputs
- `key_ops`: `acc_ops` plus the 6 input key XORs, minus key XORs absorbable into first-layer gates
- `peak_live`: peak simultaneously live values in program order (excluding the 4 output accumulators)
- `depth`: critical-path depth in LUTs
- `fusable_outputs`: number of outputs (0–4) whose final accumulation fuses into its producing LUT
- `absorbed_inputs`: number of inputs (0–6) whose key XOR can be absorbed into first-layer LUTs
- `pareto`: `true` if non-dominated on `(luts, acc_ops, key_ops, peak_live, depth)`
- `sha256`: 16-hex-char prefix of the SHA-256 of the compact `{"nodes":...,"outputs":...}` payload
- `nodes`: list of `[a, b, c, imm]` gates (`0..5` are inputs `b1..b6`; gate `i` has node id `6 + i`; `imm = f(0xF0, 0xCC, 0xAA)`)
- `outputs`: 4 node ids for DES output bits `0..3` (MSB first)

## Usage

```python
import json
from desboxes.circuit import Circuit

with open("circuits/s4.jsonl") as f:
    records = [json.loads(line) for line in f]

# Pick the lowest-depth Pareto circuit for S4
best_depth = min((r for r in records if r["pareto"]), key=lambda r: (r["depth"], r["luts"]))
c = Circuit.from_dict(best_depth)
assert c.verify(3)  # 0-based S4
print(c.to_vlut3(best_depth["id"]))
```

All 1,489 circuits are exhaustively verified by `tests/test_circuit_collection.py`
as part of `pytest`.

The underlying mathematical formulas for the DES S-box circuits are NOT copyrighted.
