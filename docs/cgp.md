# CGP with neutral drift and global repair

Design notes, engine optimizations, and lessons learned from the C11 Cartesian
genetic programming (CGP) optimizer ([`cgp/core.c`](../cgp/core.c),
[`desboxes/cgp.py`](../desboxes/cgp.py)) that reduced whole-iteration DES
`LOP3` count from 3856 to **3464** (−10.17%, 177 → 158 standalone LUTs).

For the stage-by-stage progression and compute curve see
[`improvement_history.md`](improvement_history.md); for the final 3464 assembly
and curated collection of 1,489 unique verified circuits see
[`results/cgp_s5s3/assembled.json`](../results/cgp_s5s3/assembled.json) and
[`circuits/`](../circuits/README.md).

## Design

The indexed graph representation, inactive genes, and neutral drift follow
standard Cartesian genetic programming, with post-synthesis circuit optimization
inspired by Vašíček and Sekanina (see
[CGP references](../README.md#cartesian-genetic-programming)).

### Genotype and mutations

- **Representation:** A 40-node acyclic genotype (`cgp/core.c`, C11 `-O3
  -Wall -Wextra -Werror`) where every node is a 3-input `LOP3` gate and all six
  inputs and four outputs are 64-bit truth tables. Inactive genes are retained
  in the genotype and never compacted during search, providing neutral buffer
  space for structural drift.
- **Mutations:** Point mutations change input wires, 8-bit LUT immediates, or
  output taps; multi-gene mutations modify 2–4 sampled genes; explicit bypass
  mutations rewire consumers around a gate to supply deletion pressure.
- **Verification:** Export normalizes unused operands and compacts the active
  subgraph. Python independently verifies every returned witness on all 64
  inputs and cross-checks gate and `ctx` counts against `desboxes`.

### In-context objective (`ctx`)

Inside a bitsliced DES round, each S-box output is XORed into the 32-bit half
block (`L ^= S(R ^ K)`). An S-box output gate that takes only two distinct
inputs (or has an unused operand) can absorb that accumulation XOR into the
same `LOP3` instruction, saving one instruction per round. CGP therefore
minimizes:

```text
ctx = 2 * gates - fused_outputs
```

with standalone `gates` as secondary tie-breaker and active-function novelty
(distinct complement-normalized internal truth tables) as tertiary tie-breaker
so neutral drift does not stall on the first circuit at a given cost. Across
all 8 S-boxes, `ctx` tracks whole-iteration mapped DES `LOP3` closely, with
final selection confirmed by full-netlist mapping and state-XOR elimination in
[`desboxes/lutmap.py`](../desboxes/lutmap.py).

### Exact population, near-correct archive, and neutral drift

- **Exact population:** Eight slots hold exact circuits up to a configurable
  active-gate cap (allowing temporary growth above the seed so search can cross
  higher-gate valleys). The best-fitness witness is tracked separately.
- **Near-correct archive:** 64 slots hold inexact circuits keyed by 4-output
  error pattern, active gate count, and a complement-normalized active-function
  hash. Replacement compares the four per-output error counts by Pareto
  dominance, with 1/16 exploratory acceptance.
- **Parent selection:** In repair mode (`mode=1`), search alternates between
  exact and near-correct parents. Exact-only mode (`mode=0`) rejects erroneous
  offspring once an exact parent exists.

### Global coordinate LUT repair

Every fourth proposal in repair mode runs up to three sweeps over all 40 LUTs.
For each gate, repair forces its 64-bit signal to all-0 and all-1, resimulates
its transitive descendants, and fits each of the 8 truth-table cells by its
aggregate effect on the four DES outputs (retaining existing bits on ties).
Because both ancestors and descendants can change without fixed window
boundaries, repair can bridge multi-gate structural changes that local window
SAT cannot see. It is a fast bounded coordinate descent, not a complete solver.

### Climb mode for inexact starts (`mode=2`)

Because mode 1's near-correct archive exerts no direct pressure on total
Hamming error, mode 1 cannot climb from an inexact circuit to an exact one.
`mode=2` adds a `(1+λ)` parsimony climb on `64·errors + over_cap + gates`
(with repair on every child having `1..CLIMB_RMAX` errors) until the first
exact circuit is found, then hands over to mode 1 using a shrinking gate-cap
ratchet `min(40, best_gates + CLIMB_SLACK)` down to the target cap.

## Engine performance

Several bit-identical optimizations to `cgp/core.c` (verified against a
reference build across 128 multi-million-proposal identity cases) raised
throughput by **1.28–1.38×** single-threaded on Apple Silicon and **1.69×** on
a 24-thread Ryzen 9 5900X:

1. **Early-exit `fit` and repair:** Exit `fit` immediately when no row is
   fixable, skip cells with no fixable rows, recompute `livemask` only when a
   gate's dependency mask changes, and return from `repair` as soon as the
   circuit becomes error-free.
2. **Transitive-descendant propagation:** Precompute per-gate descendant masks
   once per repair call and resimulate only affected descendants (+7.6–15%).
3. **Predecoded LUT select masks:** Predecode 8-bit immediates into a 4×2
   select-mask table (+3.9–6.3%).
4. **Dead-gene fitness inheritance:** Mutations that touch no live gate and no
   output inherit their parent's fitness without resimulation (+4.4–5.7%).
5. **Lazy scoring & optional stats:** Split scoring into `score_core`,
   `score_near`, and `score_exact`; `DESBOXES_CGP_STATS=0` skips diagnostic
   function-hash bookkeeping (+1.7–2.7%).

On the Ryzen 9 5900X (24 workers, cap 30, mode 1, S1/S8 incumbents), compiling
with `-march=znver3` reached **12.36M proposals/s** (`12.47M` with stats off),
versus `7.31M` for the initial `-mpopcnt` build. In the optimized core, time is
dominated by `fit` (52%), `score_core` (9%), `repair` (8%), `sim` (7%),
`memmove` (6%), and `descendants` (6%).

## What worked

- **Long continuous neutral drift with repair:** Short 35 CPU-second pilots
  produced zero improvements over the SAT-resynthesized baseline (3832).
  Switching to long uninterrupted trajectories (40 CPU-min to 12 CPU-h per job)
  with repair mode enabled drove the full 3832 → 3464 reduction. On controlled
  2-LUT perturbations, repair mode recovered 17/48 cases vs 0/48 for
  exact-only.
- **Fresh, diverse starting topologies (especially BSL64):** CGP from the
  initial JtR/Sovyn circuits plateaued at 3656 (−176 LOP3). Nearly all
  subsequent gains came from feeding CGP genuinely different starting
  topologies: DLJD seeds (−72 LOP3), fresh from-scratch BSL64 seeds (−64 LOP3,
  including the final S2 35/18 and S5 41/21 records), and a terminal seed for
  S3 (−8 LOP3). See [`bsl64_pilot.md`](bsl64_pilot.md).
- **Gate-cap relaxation (cap 30–34):** Raising the active-gate ceiling well
  above the target circuit size allowed CGP to traverse larger intermediate
  circuits and settle into smaller basins (−40 LOP3 on records).
- **Composed sub-circuit seeds (selectively):** Composing independently
  synthesized single- and pair-output pieces outperformed BSL64 on S1 (reaching
  44/23, tying the S1 record) and independently matched the S6 (42/21) and S7
  (41/21) records, though it lagged BSL64 on S2, S3, S5, and S8.
- **Whole-DES verification for tie-breaks:** Equal `ctx` with fewer standalone
  gates is not always better in full DES. Independent 19-gate S2 (`38/19`) and
  21-gate S6 (`42/21`) circuits lost one fusable output relative to the 20- and
  22-gate incumbents, leaving total `LOP3` unchanged while increasing peak live
  registers by +4. Always evaluating candidate swaps through
  [`desboxes/lutmap.py`](../desboxes/lutmap.py) avoided register-pressure
  regressions.

## What did not work

- **From-scratch / random starts (even with climb mode):** Mode 1 found 0/4
  exact S4 circuits in 1 CPU-h each from random genotypes. Climb mode
  (`mode=2`) solved recovery — restoring 1- and 2-output breaks in under 5 s
  (16/16), 40% live-gate breaks (7/8 in 0.4–67 s), and random 24-node starts
  (5/8 in 6–93 s). However, the recovered exact circuits were bloated (28–39
  gates), and 2 CPU-h/job of mode 1 (48 CPU-h total) failed to shrink them back
  to the 15–23-gate incumbent range. Making random starts competitive would
  require a dedicated shrink phase.
- **Restarting from converged records:** Across ~300 CPU-h of 12-hour restarts
  from existing records on S2 (`35/18`), S8 (`35/18`), S5 (`42/22`), and S3
  (`39/20`) across caps 26–34, not a single restart beat its parent. Restarts
  only helped once early on, from a brand-new, unsettled S3 record (40 → 39).
  Every late-stage record came from a fresh seed.
- **Aggressive error-gated repair and archive hygiene (`RMAX=32 + HYGIENE`):**
  Repairing every child within 32 bit-errors and protecting low-error archive
  buckets increased short-term exact returns by 3.4–4.3× in 20-second checks,
  but a controlled 600-pair sweep on BSL64 seeds (100 CPU-h) showed it hurt
  final circuit quality: **191 wins vs 286 losses, 123 ties** (sign test
  *p* < 0.001, mean −0.16 ctx; significantly worse on S2, S3, S6, and S8, with
  no box significantly improved). Both flags remain off by default.
- **Short screening runs to pick long-run seeds:** Ranking BSL64 seeds by
  5 CPU-min CGP score correlated only weakly with 12 CPU-h outcomes, and the
  final record-breaking S5 `41/21` circuit (which broke the 10% barrier at
  3464) came from an unswept BSL64 seed.
- **Exact SAT lower-bound proofs on S4:** S4 has a unique input-flip symmetry
  (`x -> x ^ 0b101111` swaps `y1 <-> y4` and `y2 <-> ~y3`), and all 16 distinct
  15-gate S4 circuits found across campaigns share the same 9+6 split on `b6`
  (9 gates over `b1..b5` compressing 32 states into 16 classes on 4 wires, then
  6 gates using `b6`). CaDiCaL proved the 6-gate tail minimal in 0.1 s and
  ruled out 5-gate (or 3-fusion 6-gate) tails across 451 canonical four-wire
  interfaces, and 7-gate 3-fusion tails across 22 five-wire interfaces.
  However, whole-box SAT lower bounds stalled at `>= 6` for single outputs and
  `>= 7` for pairs — too far below 14 to prove 15-gate optimality.

## Final CGP-optimized set (3464 LOP3)

Full-DES score `[3464, 175, 207]` (`LOP3`, peak live registers, depth) stored
in [`results/cgp_s5s3/assembled.json`](../results/cgp_s5s3/assembled.json)
(`score`, `baseline`, `circuits`). Verified by exhaustive 64-row per-S-box
truth-table checks, multi-salt 4-round DES netlist equivalence, and
whole-iteration op-count checks in `pytest`, plus historical 25-iteration
(400-round) DES25 GPU digest comparisons against the baseline:

| Box | JtR baseline (ctx / gates) | Final 3464 set (ctx / gates) | Δ gates |
|---|---:|---:|---:|
| S1 | 46 / 23 | 44 / 23 | 0 |
| S2 | 44 / 22 | 35 / 18 | −4 |
| S3 | 48 / 24 | 39 / 20 | −4 |
| S4 | 34 / 17 | 28 / 15 | −2 |
| S5 | 46 / 23 | 41 / 21 | −2 |
| S6 | 44 / 22 | 42 / 22 | 0 |
| S7 | 46 / 23 | 41 / 21 | −2 |
| S8 | 46 / 23 | 35 / 18 | −5 |
| **Total** | **354 / 177** *(3856 LOP3)* | **305 / 158** *(3464 LOP3)* | **−19** |
