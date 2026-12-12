# des-sboxes-lop3

Smaller bitsliced **DES S-box circuits for NVIDIA LOP3.LUT** (and AMD
`V_BITOP3_B32`), found by circuit search. The eight S-boxes use **158 gates**
total, against the **177** of the reference set shipped in
[John the Ripper](https://github.com/openwall/john) — a **10.7 % reduction**.
In the full bitsliced-DES encryption round the gain carries through to
**3464 vs 3856 three-input logic ops**, **10.2 % fewer**, which on an
RTX 2080 Super translates to measurably higher key-search throughput.

This repository is the reproducible pipeline: the search engine that finds the
circuits, the evaluator that proves they compute DES correctly, and the GPU
benchmark harness (`scripts/net_kernel.py`, `scripts/gpu_build.py`,
`scripts/gpu_run.py`) that measures the 3464 set against the 3832 SAT baseline
(the 3856 John the Ripper reference figures below are measured against upstream
`openwall/john`).

## Result

| S-box | S1 | S2 | S3 | S4 | S5 | S6 | S7 | S8 | **Total** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **this work** | 23 | 18 | 20 | 15 | 21 | 22 | 21 | 18 | **158** |
| [JtR (Sovyn Y., 2024)](#bitsliced-des-and-s-box-search) | 23 | 22 | 24 | 17 | 23 | 22 | 23 | 23 | 177 |

Gate = one [3-input bitwise lookup](#ternary-logic-instructions) (`LOP3.LUT`
on NVIDIA, `VPTERNLOGD/Q` on AVX-512, `V_BITOP3_B32` on AMD CDNA4).
The assembled set is in [`results/cgp_s5s3/assembled.json`](results/cgp_s5s3/assembled.json); its
`score` field `[3464, 175, 207]` is the whole-iteration in-context LOP3 count,
peak live registers, and depth.

Beyond the headline assembled set, [`circuits/`](circuits/README.md) ships a
curated, exhaustively verified collection of **1,489 unique S-box circuits**
across S1–S8 (including 22-gate S1 and 21-gate S6 standalone circuits totaling
**156 standalone LUTs**, plus low-depth and low-register-pressure Pareto
variants).

## Measured throughput (RTX 2080 Super)

See [`docs/benchmarks/`](docs/benchmarks/README.md) for a side-by-side overview
of all five benchmark types (plus the multi-GPU
[`hardware_survey.md`](docs/benchmarks/hardware_survey.md)), and
[`docs/benchmarks/gpu_bench_3464.md`](docs/benchmarks/gpu_bench_3464.md) for
full DES25 numbers and methodology.

| Kernel | This work | JtR | Delta |
| --- | ---: | ---: | ---: |
| Bitsliced DES25 (crypt), sustained | 1989.8 Mc/s | 1830.0 Mc/s | **+8.7 %** |
| …with on-device key counter-sweep | 2057.3 Mc/s | — | **+12.4 %** |
| …with fixed-bit specialization (`spec_L20`, realizable full sweep via SASS patcher) | 2218.6 Mc/s | — | **+21.2 %** |
| …with fixed-bit specialization (`spec_L16`, padded grid / partial sweep) | 2260.1 Mc/s | — | **+23.5 %** |

For single-DES known-plaintext key search, a register-resident ciphertext
match (no per-key global store) reaches **73.5 GDES/s** on the 2080 Super with
the hoisted-loop / two-stage-exit / banked variant — see
[`docs/benchmarks/des1_in_register_match.md`](docs/benchmarks/des1_in_register_match.md).

## Layout

```
desboxes/        Python package: CGP search, DES net, LOP3 mapping, evaluator
cgp/             C core for the circuit search (throughput-critical inner loop)
engine/          From-scratch C11 S-box seed synthesizers (lop3synth + CPU BSL64)
scripts/         GPU build/benchmark harness, SASS patchers, and CGP/CUDA utilities
tests/           Correctness suite (evaluator, DES net, CGP, resynthesis, …)
circuits/        Curated collection of 1,489 unique verified S-box circuits (JSONL + manifest)
results/         The assembled 158-gate set, per-S-box circuits, and benchmark JSONs
docs/            Method and result write-ups
docker/          CUDA build image for the GPU kernels
```

## Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'

# 1. Verify the shipped circuits compute DES correctly and count the gates
pytest -q

# 2. Build and benchmark the CGP C core
make -C cgp          # builds build/cgp.so (or `make -C cgp win-popcnt` on Windows)
python scripts/cgp_bench.py --help

# 3. Build and benchmark the GPU kernels (needs an NVIDIA GPU + the docker image)
python scripts/gpu_build.py --help
python scripts/gpu_run.py --help
```

The evaluator (`desboxes/desnet.py`, `desboxes/circuit.py`) checks every circuit
against the FIPS 46-3 DES specification, producing identical ciphertexts;
`tests/` encodes those checks. Gate counts come straight from the circuit node
lists, so the headline numbers are re-derivable from `results/` and `circuits/`
without trusting this README.

## How the circuits were found

Cartesian Genetic Programming (`cgp/core.c`) over the 3-input-LUT basis, seeded
from best-known circuits and from fresh unbiased BSL64 engine runs (`engine/`).
Because mapping a full 16-round DES netlist inside the hot loop would be far too
slow, CGP scores each candidate S-box with a fast local proxy
(`ctx = 2 * gates - fused`) that rewards *fusable outputs* — output gates with
at most two effective inputs and no internal reuse. After a search finishes, `desboxes/desnet.py` wires all eight S-boxes into a
full 16-round DES netlist and `desboxes/lutmap.py` cashes in those fusable
outputs plus round-to-round state-XOR (`R = L ^ y`) elimination via 3-LUT
technology mapping and gate elimination, producing both the true whole-iteration
LOP3 count (`3464`) and the compressed netlist compiled into the GPU kernels.

Details in [`docs/cgp.md`](docs/cgp.md),
[`docs/improvement_history.md`](docs/improvement_history.md), and
[`docs/cross_sbox.md`](docs/cross_sbox.md).

## References

### Bitsliced DES and S-box search

- NIST (1999). [Data Encryption Standard (DES)](https://csrc.nist.gov/pubs/fips/46-3/final).
  FIPS 46-3 (withdrawn), the source specification for the DES S-box tables.
- Eli Biham (1997). [A Fast New DES Implementation in Software](https://doi.org/10.1007/BFb0052352).
  FSE 1997, LNCS 1267, pp. 260–272. Introduces bitsliced DES in software.
- Matthew Kwan (2000). [Reducing the Gate Count of Bitslice DES](https://eprint.iacr.org/2000/051).
  IACR Cryptology ePrint Archive, report 2000/051.
- Solar Designer (2011). [John the Ripper 1.7.8: DES speedup](https://openwall.com/lists/john-users/2011/06/22/1).
  Openwall release note describing Roman Rusakov's S-box circuit search and
  Solar Designer's work on the gate sets, instruction scheduling, and integration.
- John the Ripper's [`sboxes-t.c` (commit `37bebbe4`)](https://github.com/openwall/john/blob/37bebbe4b6442c8dd3888e5848ef062c0783e9f3/src/sboxes-t.c#L1-L25)
  credits Sovyn Y. (2024-02-28) for the 177-gate ternary baseline,
  DeepLearningJohnDoe (v0.1.6, 2015-07-19) for the 188-gate alternative set,
  and Roman Rusakov for an alternative 17-gate S4. The header also credits
  Solar Designer for the C representation.
- Ya. R. Sovin, I. R. Opirsky, and V. O. Komarnytsky (2025).
  [Finding Bitsliced Representations of Large S-Boxes Based on Ternary Logical Instructions](https://journals.duikt.edu.ua/index.php/dataprotect/en/article/view/3177).
  *Modern Information Security*, 1(61), pp. 153–164. DOI `10.31673/2409-7292.2025.017435`.
  Describes BSL64 and reports the DES circuits in Tables 5–6.
- Y. R. Sovyn, Volodymyr Khoma, and I. R. Opirskyy (2023).
  [Minimization of BITSLICED-representation of 4×4 s-Boxes based on ternary logic instruction](https://doi.org/10.23939/csn2023.01.103).
  *Computer Systems and Networks*, 5(1), pp. 103–113. Earlier ternary-LUT
  search for 4-bit S-boxes.
- Marcus Dansarie (2021). [sboxgates: A program for finding low gate count implementations of S-boxes](https://doi.org/10.21105/joss.02946).
  *Journal of Open Source Software*, 6(62), article 2946. The tool used as a
  comparison in the BSL64 paper incorporates ideas from [SBOXDiscovery](https://github.com/tripcode/SBOXDiscovery).

### Cartesian genetic programming

- Julian F. Miller and Peter Thomson (2000). [Cartesian Genetic Programming](https://doi.org/10.1007/978-3-540-46239-2_9).
  EuroGP 2000, LNCS 1802, pp. 121–132. Introduces the indexed graph encoding
  and studies neutral search.
- Julian F. Miller, ed. (2011). [Cartesian Genetic Programming](https://doi.org/10.1007/978-3-642-17310-3).
  Springer, Natural Computing Series. Covers inactive genes and includes a
  chapter on the evolution of electronic circuits.
- Zdeněk Vašíček and Lukáš Sekanina (2011).
  [Formal verification of candidate solutions for post-synthesis evolutionary optimization in evolvable hardware](https://doi.org/10.1007/s10710-011-9132-7).
  *Genetic Programming and Evolvable Machines*, 12, pp. 305–327. Related
  work on CGP-based circuit optimization with SAT equivalence checks.

### Exact synthesis and resynthesis

- Winston Haaswijk, Mathias Soeken, Alan Mishchenko, and Giovanni De Micheli
  (2020). [SAT-Based Exact Synthesis: Encodings, Topology Families, and Parallelism](https://doi.org/10.1109/TCAD.2019.2897703).
  *IEEE Transactions on Computer-Aided Design of Integrated Circuits and
  Systems*, 39(4), pp. 871–884. Reference for the fence experiments.
- Carsten Sinz (2005). [Towards an Optimal CNF Encoding of Boolean Cardinality Constraints](https://doi.org/10.1007/11564751_73).
  CP 2005, LNCS 3709, pp. 827–831. Sequential encoding for the solver's
  at-most-one constraints.
- Alan Mishchenko, Robert Brayton, Jie-Hong Roland Jiang, and Stephen Jang
  (2011). [Scalable Don't-Care-Based Logic Optimization and Resynthesis](https://doi.org/10.1145/2068716.2068720).
  *ACM Transactions on Reconfigurable Technology and Systems*, 4(4), article 34.
  Related work on SAT-based optimization with local windows and don't-cares.
- Ko Stoffelen (2016). [Optimizing S-Box Implementations for Several Criteria Using SAT Solvers](https://doi.org/10.1007/978-3-662-52993-5_8).
  FSE 2016, pp. 140–160. Related work on SAT-based S-box circuit synthesis.

### Ternary logic instructions

- NVIDIA. [PTX ISA, `lop3.b32`](https://docs.nvidia.com/cuda/parallel-thread-execution/#logic-and-shift-instructions-lop3)
  defines the LUT immediate. [CUDA Binary Utilities, Turing instruction set](https://docs.nvidia.com/cuda/cuda-binary-utilities/#turing)
  lists the corresponding SASS `LOP3` opcode, displayed as `LOP3.LUT` in disassembly.
- Intel. [Intel 64 and IA-32 Architectures Software Developer's Manual, Volume 2](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html),
  instruction entry `VPTERNLOGD/VPTERNLOGQ` (“Bitwise Ternary Logic”).
- AMD. [CDNA4 Instruction Set Architecture Reference Guide](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf),
  §12.11, instruction `V_BITOP3_B32`.

## License & attribution

This project's code and circuits are released under the [MIT License](LICENSE).
The underlying DES S-box tables and mathematical formulas are NOT copyrighted.

AI models — **Gemini**, **Claude**, and **Sol** — were used extensively in the
design, implementation, experimentation, and documentation of this project.
