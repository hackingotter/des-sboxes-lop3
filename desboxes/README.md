# `desboxes/`

Python package implementing the DES S-box LOP3 circuit representation,
verification against FIPS 46-3, whole-DES netlist technology mapping,
CGP search bridge, and SAT-based window resynthesis.

## Core representation & baseline

| Module | Purpose |
| --- | --- |
| [`sboxes.py`](sboxes.py) | The 8 standard FIPS 46-3 DES S-box tables (`sbox_lookup`) and 64-bit bitsliced target columns (`target_columns`). |
| [`circuit.py`](circuit.py) | Straight-line 3-input `LOP3` circuit model (`Circuit`, `LOP3`), 64-row bitsliced simulation (`simulate`), exhaustive verification (`verify`), dead-code compaction (`compacted`), cost metrics (`lut_count`, `acc_count`, `key_count`, `peak_live`, `depth`, `fusable_outputs`, `absorbed_inputs`), and C / ternary-LUT emitters (`to_c`, `to_vlut3`). |
| [`schedule.py`](schedule.py) | Exact gate scheduler (`min_peak_order`) to minimize peak simultaneously live registers of standalone S-boxes (used by `resynth.py`; optional for CGP and GPU kernel builds, where `ptxas` schedules the full netlist). |

## Whole-DES netlist & technology mapping

During CGP search, `cgp/core.c` scores single S-boxes with a fast local proxy
(`ctx = 2 * gates - fused`) that rewards leaving a free operand slot on output
gates. Once a search finishes, `desnet.py` and `lutmap.py` run on the full
16-round DES netlist to cash in that potential — folding fusable outputs into
round accumulation XORs, eliminating round-to-round state XORs (`R = L ^ y`),
and producing the compressed netlist used for final scoring and GPU kernel
builds.

| Module | Purpose |
| --- | --- |
| [`desnet.py`](desnet.py) | Builds a full 16-round bitsliced DES `Netlist` (`build`) with E-expansion, salt swaps (`salted_e`), PC2 round keys, S-boxes, and P-permutation XOR accumulations; verifies end-to-end equivalence against a table-lookup DES reference (`reference`, `check`); and feeds `lutmap.py` and GPU kernel generation. |
| [`lutmap.py`](lutmap.py) | Lossless 3-input LUT (`LOP3`) compressor for a whole DES `Netlist`: converts CGP's fusable-output potential and cross-boundary XORs into actual LOP3 savings via 3-cut technology mapping (`enumerate_cuts`, `map_netlist`, `mapped_netlist`) and greedy gate elimination (`eliminate`). |

## Circuit search

| Module | Purpose |
| --- | --- |
| [`cgp.py`](cgp.py) | `ctypes` interface to the C11 Cartesian Genetic Programming core (`cgp/core.c`), converting `Circuit` objects to/from fixed-size C genotypes (`genotype`, `circuit`) and running search trials (`run`). |

## SAT resynthesis

The following modules implement SAT-based resynthesis and exact-synthesis experiments, which had
limited utility early on and little after that.

| Module | Purpose |
| --- | --- |
| [`resynth.py`](resynth.py) | SAT-based local window resynthesis: extracts subcircuit windows (`make_window`, `random_window`), synthesizes smaller LOP3 replacements (`synthesize`), splices winners back in (`splice`), and drives iterative optimization (`optimize`). |
| [`keyxor.py`](keyxor.py) | Key-XOR-aware window resynthesis (`optimize_key`, `key_score`) targeting absorption of input key XORs into first-layer S-box gates (dead end: break-even standalone and a net loss in full-DES context; see [`docs/cross_sbox.md`](../docs/cross_sbox.md)). |
| [`odc.py`](odc.py) | Exact joint observability don't-care (ODC) relations (`output_relation`, `relation_clauses`) for convex windows. Relax a subcircuit window's specification during resynthesis. |
| [`large_search.py`](large_search.py) | Cross-boundary SAT resynthesis across multiple S-boxes, key XORs, and round boundaries on a whole `desnet.Netlist` (`net_window`, `net_splice`), using counterexample-guided synthesis (`cegis`) and arbitrary-width bitwise verification (`lut`, `mismatches`) for windows up to 14 inputs. |
| [`topo_exact.py`](topo_exact.py) | Topology-family ("fence") exact SAT synthesis (`Encoder`, `fences`, `dags`, `solve_sequential`, `solve_parallel`) with symmetry breaking and lower-bound pruning. |
