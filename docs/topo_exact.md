# Topology-family (fence) exact synthesis for 11–12-gate windows

**Result: stopped at stage 3. No improvement found.** Splitting the
window-resynthesis SAT query by topology family is *slower* than the
monolithic query on our windows, both in wall time on 10 cores (0.56×) and
in CPU (about 12× more). On 3 of 4 sampled 11–12-gate windows the estimated
cost is above 4 core-hours per window, and that estimate is only a lower bound.
That is well over the 1 core-hour gate, so the stage-4 pilot was not run.
One useful by-product: lexicographic gate-order symmetry breaking speeds up the
monolithic encoding by **1.36×** in aggregate. Also, one 11-gate window
(Sovyn S1) was proven locally optimal in about 5 s, by the old encoding as well.

Code: [`desboxes/topo_exact.py`](../desboxes/topo_exact.py) (library). (The
exploratory pilot runners and raw JSONL sweep logs from the working repository
are omitted since the fence-splitting approach was dropped.)

## Method

The fence partition follows Haaswijk, Soeken, Mishchenko, and De Micheli's
2020 work on [SAT-based exact synthesis](https://doi.org/10.1109/TCAD.2019.2897703).
For related window and don't-care methods, see the
[resynthesis references](../README.md#exact-synthesis-and-resynthesis).

* **Encoding.** `Encoder` re-implements `resynth.synthesize(compact=True)`
  clause for clause: strictly increasing operand slots,
  [Sinz's sequential at-most-one encoding](https://doi.org/10.1007/11564751_73),
  consecutive gates with non-decreasing last slot, the complement
  normalization (LUT bit 0 is false unless the gate directly drives a
  fixed-polarity output), and the "every gate used" rule. Rows are added
  incrementally, so a single solver runs counterexample-guided inductive
  synthesis (CEGIS, see [Solar-Lezama, 2008](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-176.html)).
  It starts from 8 care rows and adds up to 8 counterexamples per spurious
  model. UNSAT on a subset of rows implies UNSAT. Every SAT model is checked
  on all rows.
* **Extra symmetry breaking (sound, on by default):**
  * `ignored_inputs`: an operand slot that the LUT ignores must read a window
    input. This is possible because windows always have at least 3 inputs.
  * `lex`: consecutive gates are lexicographically non-decreasing on
    (s2, s1, s0, imm). This is applied unconditionally. Proof sketch: sort
    the gates by (level, key) bottom-up. A gate that reads its predecessor
    has a strictly larger s2, and a gate on a higher level reads a gate whose
    index exceeds every operand of the lower level. So this order exists for
    every circuit, and it satisfies the old last-slot rule too. The
    equal-prefix indicator variables are only ever forced true, so a
    spurious true value only restricts the solver further.
* **Fences = assumption cubes.** Each solution has a unique level profile
  (n_1..n_L), and sorting by level keeps the old ordering rule valid. Fixing
  the fence needs only *negative unit literals*:
  * no gate reads a gate on its own level;
  * a level-l gate's last slot selects a level-(l-1) gate. Because slots
    increase strictly and gates come after inputs, this is equivalent to
    "reads some level-(l-1) gate".

  The fences therefore partition the solution space of the already-verified
  encoding. The cubes are solved independently by a pool of processes. Each
  process keeps one incremental solver per window, so learned clauses carry
  across the cubes that process handles.
* **Pruning:**
  * The number of top-level gates must be at most q (the number of window
    outputs), because they have no consumer and so must be outputs.
  * For l < L, n_l ≤ 3·(gates above) + q. This bound almost never bites.
  * Optional cone bounds (`output_lower_bounds`, `fence_ok`, `max_cones`).
    An exact single-output synthesis gives c_o, a lower bound on the gates
    needed for output o. An output may not select a gate whose largest
    possible cone in the fence is smaller than c_o. On one 10-gate window
    (c = [2,2,4,4,5]) this pruned 5 of 248 fences. It cost 25 s to compute,
    and it was not used in the measurements below.
* **Finer skeletons (exact gate-to-gate DAGs, `dags`).** These use
  per-gate-pair lex pruning and the at-most-q-sinks rule. Counts for q = 6
  are 472 (r = 5), 8,042 (r = 6), 203,893 (r = 7), and more than 2,000,000
  (r = 8; enumeration capped). A sequential run over all 8,042 DAG cubes on
  six 7-gate windows matched the old method on easy windows. On the one hard
  window it took 57 s against 70 s for the old method and 37 s for
  sequential lex fences. The counts grow about 25× per gate, so DAG cubes are
  out of reach for r = 10–11.

Fence counts (compositions with top ≤ q; the n_l bound removes almost none):

| r (target) | q=1 | q=2 | q=4 | q=8 | q=10 |
|---|---:|---:|---:|---:|---:|
| 8 | 60 | 94 | 120 | 128 | 128 |
| 9 | 120 | 188 | 239 | 255 | 256 |
| 10 | 239 | 376 | 478 | 510 | 512 |
| 11 | 478 | 750 | 956 | 1020 | 1023 |

## Stage 1: correctness

This stage compares SAT/UNSAT answers with `resynth.synthesize` for
r ∈ {k (only for k ≤ 5), k−1, k−2}. It checks the parallel fence solver, the
sequential fence solver and the old method. Windows come from ours, Sovyn
(`jtr`), DLJD and random 14-gate circuits; the random circuits supply
reducible windows.

| Run | Code | Windows | Queries | Agree | SAT at r<k (reductions) |
|---|---|---:|---:|---:|---:|
| Baseline | before lex | 64 (4–7 gates) | 164 | 164 | 13 |
| Lex only | lex, ignored_inputs off | 20 (5–7) | 47 | 47 | 3 |
| Final | final (lex + ignored_inputs) | 52 (4–6) | 150 | 150 | 7 |

There were no disagreements. Every SAT solution was checked on all care rows
(`mismatches`) and spliced. Its output tables were compared with the
original circuit. For real S-boxes `Circuit.verify` was also run, and the
gate count was checked. The unit test additionally asserts that each SAT
model lies in the fence cube that produced it. In stage 2, all five methods
also agreed (UNSAT) on all 24 windows.

## Stage 2: calibration (9–10 gates, r = k−1)

Selection: 40 random windows (ours and Sovyn, at most 9 inputs). The old
`compact` method was run with a 60 s cap, 10 at a time, and settled 24 of
them; all 24 are UNSAT. On those 24 windows, three methods ran concurrently
on one core each: old CEGIS, the sequential fence method, and monolithic
lex. The parallel fence method then ran alone on 10 workers. Each method had
a budget of 4× the old time plus 10 s.

| method | settled | aggregate wall speedup vs old compact | median | geomean |
|---|---:|---:|---:|---:|
| old CEGIS (`large_search.cegis`) | 24/24 | 0.96× | 1.01× | 0.90× |
| **monolithic + lex + ignored_inputs + CEGIS** | 24/24 | **1.36×** | 1.21× | 1.19× |
| fences, sequential (1 core) | 24/24 | 0.54× | 0.68× | 0.61× |
| fences, parallel (10 cores) | 22/24 | 0.56× | 0.65× | 0.67× |

The parallel fence method used 12.2× the CPU of old compact in aggregate.
Fences per window were 126–128 (r = 8) and 255–256 (r = 9).
The cost is concentrated in a minority of fences, typically wide and shallow
ones such as (4,5) or (3,5,1). Each of these costs as much as the whole
monolithic proof, or more. Example, one 10-gate ours-S4 window with
(c,q) = (8,5) and fence (4,5), times in CPU-s under 6-way contention:

| variant | CPU-s |
|---|---:|
| lex + CEGIS | 93 |
| CEGIS without lex | 206 |
| lex, 32 initial rows | 248 |
| lex, all 64 rows | 259 |
| without ignored_inputs or lex | 265 |
| all rows, without lex | > 300 |

The monolithic encodings, old and new, timed out at 300 s on that window.

**Why fences lose here.** Our gates are 3-input with free LUTs and up to 10
outputs, and the care sets are small. Most refutation work is shared
reasoning about input selections and LUT bits that holds across topologies.
In the monolithic query [CaDiCaL](https://github.com/arminbiere/cadical) learns
this once. In the cube split, each hard cube re-derives it. Per-worker
incremental solvers keep a little of
that work, but only within the cubes one worker handles. The
topology-family speedups in the paper are for single-output, 2-input-gate
synthesis, where topology is most of the search space. That is not the case
here.

## Stage 3: scaling estimate (stop)

For each window, 20 random fences were each solved from scratch with a 60 s
cap per fence, 10 at a time. In this table, "timeouts" counts fences out of
the 20 sampled that hit the cap. The estimate is (mean sampled CPU) ×
(fence count). Timeouts enter at their cap, so the estimate is a lower bound.

| set | S | gates | in | out | fences | timeouts | median fence CPU | est. core-hours (≥) | monolithic lex (300 s) | old compact (300 s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| ours | 1 | 12 | 6 | 10 | 1023 | 6 | 42.9 s | 8.75 | timeout | timeout |
| ours | 4 | 11 | 9 | 4 | 478 | 19 | 52.5 s | 6.92 | timeout | timeout |
| Sovyn | 5 | 11 | 6 | 8 | 510 | 7 | 43.4 s | 4.19 | timeout | timeout |
| Sovyn | 1 | 11 | 6 | 9 | 511 | 0 | 1.6 s | 0.22 | **UNSAT 6.6 s** | **UNSAT 4.5 s** |

Three of the four windows are estimated at more than 4 core-hours by fences.
They are also unresolved at 300 s monolithic, by both the new and old
encodings. **This is above the ~1 core-hour gate, so stage 4 was not run.**
The Sovyn S1 11-gate window is locally optimal: there is no 10-gate
replacement on its care set. This window was easy for both encodings.

## Certificates

Per fence, a DRAT certificate can be produced in three steps.
1. Run a fresh, proof-enabled solver on the base CNF plus the cube's unit
   clauses plus the final CEGIS row set. The rows are clauses, so the
   CNF/DRAT pair is self-contained. This is what `synthesize(certificate=...)`
   does for the monolithic encoding.
2. Check every fence's proof with [drat-trim](https://github.com/marijnheule/drat-trim).
3. The "fences partition the solutions" argument is the metaproof. It rests
   on the level-sort argument above, and it is not machine-checked.

The lex and ignored-input rules add symmetry-breaking clauses whose soundness
is likewise argued rather than proved. Monolithic proofs with lex are a
simpler route, because they need only one CNF.

## Recommendation

* **Fence / partial-DAG cube-and-conquer is a dead end for this problem on
  CPUs.** It loses even with 10 cores, and moving it to the 24-core PC
  cannot recover a 12× CPU inflation.
* **Adopt the lex and ignored_inputs symmetry breaking** in
  `resynth.synthesize`. It gives about 1.36× monolithically, and it is
  verified on 361 cross-check queries plus the 24 calibration windows.
* Hard 11–12-gate windows need more than 300 s monolithic. The PC would at
  best run 24 independent monolithic window queries at once (window-level
  parallelism, not cube splitting). That allows a modest sweep of the easier
  windows (≤ 6 inputs, ≤ 1 h cap), not an exhaustive one.
* Things that could change the picture, none of them tested here:
  * stronger encoding-level bounds, i.e. cone or cardinality lower bounds
    inside the SAT rather than per cube;
  * window-input permutation symmetry when inputs are interchangeable on
    the care set;
  * a different solver backend with preprocessing (Kissat is not
    installed);
  * cubes generated from the solver's own lookahead (march-cu style) instead
    of from topology.

## Verification of the stage-3 estimates, and an 11-gate sweep

Verified with a portable process-pool runner across the 24-core PC and the Mac.
Here "mono" means the whole window as one query, with lex and
ignored-input rules and CEGIS (no cube).

### Estimates vs. reality (CPU core-hours, r = gates - 1, all UNSAT)

| window | fences | stage-3 est (52 s cap) | same 20 fences uncapped -> est | full fence run | mono |
|---|---|---|---|---|---|
| Sovyn S1, 11 g | 511 | 0.22 | 0.26 | **0.27** | 7 s |
| Sovyn S5, 11 g | 510 | >= 4.19 | 12.4 | **13.48** | **1.51 h** |
| ours S1, 12 g | 1023 | >= 8.75 | ~33 | not run | **426 s** |
| ours S4, 11 g (9 inputs) | 478 | >= 6.92 | >= 851 (17/20 hit 2 h) | not run | timeout at 12 h (unknown) |

* The sampling method itself is sound: uncapped, 20 fences predicted the
  full Sovyn S1 / S5 runs to within 4 % / 8 %.
* The stage-3 numbers were too low because timeouts were counted at the
  52 s cap: 3.2x (S5), 3.8x (ours S1), >100x (ours S4). They were lower
  bounds, as labelled, but not useful ones once timeouts were common.
* Mono beats the fence split by 9x to ~280x on every window measured. This
  confirms the dead-end verdict above; 11-12-gate proofs must be mono.

### 11-gate sweep (random windows, <= 6 inputs, mono, 1 h cap)

87 distinct windows (Mac seed 11, PC seed 12): **61 proven optimal, 26
timeouts, 0 improvable.** By set: Sovyn 32 UNSAT / 9 timeout, ours 29 / 17.
The number of window outputs predicts hardness: every window with >= 8
outputs was proven (most in < 10 min); every one with <= 6 outputs timed
out. Many outputs constrain the solver; few-output windows (deep, chain-like
cones) are where the 1 h cap is not enough.

ours S4 (9 inputs, 4 outputs) stays open: mono timed out at 12 h, and the
fence split would cost >= 851 core-h. It fits the pattern above: few
outputs and many inputs make the hardest queries.
