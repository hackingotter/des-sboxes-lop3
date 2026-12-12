# BSL64 seed pilot for DES S2 and S8

Sovyn, Opirskyi, and Komarnytskyi's 2025 paper adapts BSL64 to DES by working
directly with four 64-bit truth-table columns. Each completed output and its
intermediate gates join the pool for later columns. The two-stage search first
looks for a selector `a` and a signal `b` that cover at least `h_ab` rows
exactly. On the other rows it looks for `c` and a two-input function `f(b,c)`.
The final LUT returns `b` where `a=0` and `f(b,c)` elsewhere. The selector
can come from the inputs, intermediate gates, or completed outputs. The
paper also describes a nested split for early outputs that need deeper
completion. [BSL64 paper, pp. 157–163](https://journals.duikt.edu.ua/index.php/dataprotect/en/article/view/3177)

**Why BSL64 is used for seeding rather than as a standalone optimizer:**
BSL64 uses breadth-first search, but it does not search the space of complete
circuits in gate-count order. It builds the S-box output by output using
bounded breadth-first searches to extend the partial circuit, filtering partial
matches before trying to complete them. A route that spends an extra gate on an
early output can create an intermediate signal that saves several gates on
later outputs, yet the output-by-output filter can discard that route early —
and giving the published algorithm more time does not bring those routes back.
That makes BSL64 valuable here as a fast generator of diverse, unbiased
starting topologies that CGP can then optimize jointly across all four outputs.

I found no public source for the authors' Python/PyOpenCL generator. The S2
and S8 Table 6 gate lists match the [Sovyn/JtR baseline variants](../README.md#bitsliced-des-and-s-box-search)
gate for gate after translating wire names. Table 5 gives the size
references below, including the [`sboxgates` comparison](https://doi.org/10.21105/joss.02946).
The pilot used those published reference circuits as controls and verified each
on all 64 rows.

| Box | sboxgates gates (Table 5) | Sovyn/JtR ctx / gates | DLJD ctx / gates | 3576 incumbent ctx / gates |
| --- | ---: | ---: | ---: | ---: |
| S2 | 26 | 44 / 22 | 48 / 24 | 39 / 20 |
| S8 | 28 | 46 / 23 | 46 / 23 | 37 / 19 |

At the time of this pilot, the frozen CGP incumbent scored `[3576, 175, 205]`
after full DES mapping (including S7 at ctx 41 / 21 gates). The matched pilot
jobs targeted S2 and S8.

## Implementation

[`engine/bsl64/main.c`](../engine/bsl64/main.c) implements a bounded CPU
adaptation. It reuses [`lop3synth`](../engine/README.md)'s circuit
representation (`circ.c`), polarity folding, masked closure (`closure.c`), and
recursive care-mask builder (`build.c`). Earlier `lop3synth` experiments showed
that the recursive builder was stronger at finishing from a good intermediate
gate pool than at producing the first output from scratch. This pilot uses
BSL64's first-half constraint to build that pool.

- The first stage tries both polarities of every primary selector and retains
  alternative three-LUT implementations of the same cofactor when their
  intermediate truth tables differ. A search over pairs of one-LUT prefixes
  enumerates compatible selector cells by their constraints on the other
  LUT's immediate. Later stages also use previously computed gates and
  outputs as operands.
- Search lanes use several coverage floors from 24 to 32 rows. Some first
  halves can use up to four new LUTs. Given `a`, the builder searches for a
  matching `b`. Given `b`, it can construct an `a` that excludes every
  mismatch. Neither operand is restricted to the primary inputs.
- After an exact first half, the engine derives care constraints for `c` in
  the two `b` cells. It searches one- to three-LUT completions and tries a
  nested split when short closures fail. The bounded recursive builder (`build.c`) can
  finish the nested care mask with the outer selector split fixed. A
  whole-output Shannon fallback is recorded separately.
- A beam carries up to six distinct gate pools through the second output for
  each order. Later outputs can favor an early trace because it closes with
  fewer new gates. Each restart attempts all 24 output orders.
- The paper uses GPU breadth-first expansion. The CPU version uses bounded
  search of three-LUT chains, sampled candidates in the larger pools, and
  randomized don't-care completions. These are implementation choices.
- Every emitted circuit is re-simulated in C and verified against the DES
  tables in Python. The archive preserves distinct sets of live intermediate
  truth tables modulo complement. It records every originating output order,
  restart, and per-output method for each retained signature. The CGP arm
  uses traces with at least one BSL64 split. All-Shannon or direct-only
  traces stay in the archive for diagnostics.

## Matched design

The pilot froze the reference netlists, incumbent, and settings up front. At each
box and absolute cap (30 and 34), it ran four matched RNG replicates across
BSL64, Sovyn/JtR, DLJD, and the incumbent. Each job received 900 CGP process CPU
seconds, for 64 jobs and 16 scheduled CPU-hours overall. Each BSL64 cell started
with the smallest eligible seed, then selected three more within two gates of it
by maximizing minimum distance between intermediate-function sets. Unseen output
orders broke diversity ties. Each control repeated its one published or
incumbent start across the same RNG seeds. This compares a portfolio of BSL64
starts with repeated control starts under the same aggregate CGP budget.

The CGP jobs opt into `strict_cap`, which excludes over-cap proposals from
both populations and from the reported best. The emitted job file passes the
same absolute cap to each arm even when seed sizes differ. The worker
requires a library built with strict-cap support.

The pilot report rechecks every result's truth table, ctx, gate cap, and
CPU budget. It records verified best ctx per cell, its delta against the
incumbent, time to the last strict improvement, and how many matched trials
completed. It also maps the overall assembly formed from strict ctx
improvements. Generator CPU and wall time, closure checks, attempted and
verified traces, and distinct signatures are reported per box separately
from CGP time. Historical generation costs for the published and incumbent
controls are unavailable.

## First-run diagnosis

The frozen generation run took 1.67 CPU seconds for S2 and 1.78 for S8.
Of 384 attempts per box, S2 completed 144 and S8 completed 97. Every
completed trace began with the primary-input Shannon fallback. The 8 S2
and 34 S8 traces using the BSL64 split each used it for exactly one of
the four outputs. Measured across completed traces, the smallest first
cones were 8 gates for S2 and 9 for S8. Sovyn's were 6 and 7.

Counting each new gate once, when its first output cone uses it, gives
the following comparison in the published output order for each box.
Output indices are zero-based.

| Box | Output order | Sovyn's new LUTs per output | Best generated in the same order |
| --- | --- | --- | --- |
| S2 | 1, 0, 3, 2 | 6 + 5 + 5 + 6 = 22 | 8 + 9 + 9 + 8 = 34, Shannon on all four |
| S8 | 1, 3, 0, 2 | 7 + 6 + 5 + 5 = 23 | 10 + 10 + 5 + 8 = 33, one BSL64 split |

The first-output gap is compounded by the cost of extending its gate
pool. Changing the output order by itself cannot account for the result.
The best selector-using starts across all orders were S2 at 35 gates
and S8 at 33 gates.

Two published first-output witnesses show where the implementation
differs from what is needed:

- **S2 y1.** The final `LOP3(t0,t1,t4,0xd2)` has a split using
  `a=~t1, b=t0`. It covers 24 rows with 2 new gates before completion,
  and the pilot requires 28 rows. The other split using those same final
  operands has `a=t4, b=t0`. It covers 38 rows and needs 4 prefix gates,
  while the pilot permits 3. The published second output also uses a
  26-row split at its two-gate prefix. Table 3's coverage floor and
  depth budget therefore exclude concrete Table 6 witnesses.
- **S8 y1.** The final `LOP3(x0,t2,t5,0x6c)` covers 32 rows
  with `a=x0, b=t2`. Both bounds permit this prefix in principle.
  On `x0=0`, `t2` depends on all five remaining inputs. Any two
  3-input LUTs for a five-input function must partition the inputs into
  three feeding the inner LUT and two feeding the outer LUT directly.
  In each of the ten such partitions, the four outer assignments
  induce at least two different nonconstant inner truth tables after
  quotienting by complement. A single inner LUT would permit at most
  one class, so the guided two-LUT path cannot reach that cofactor.
  The blind prefix path can sample three LUTs. After that prefix,
  Sovyn's complementary half adds three more LUTs before the final
  join, while the pilot's guided masked closure stops at two and
  falls back to existing-selector fits or primary-input Shannon splits.

The missing piece is a target-directed frontier on both sides of the
split. The current code samples whole prefixes, or holds an existing
selector fixed and takes the first one- or two-LUT match for the other
operand. It cannot deliberately grow a selector and then match its
partner, and it discards alternative completions that match the same
care rows but expose different full truth tables. Each output commits
to one extension before seeing reuse on later outputs.

## Verified directed search

The regressions exercise S2's 24-row selector, S8's three-LUT cofactor
and completion, and the production builder's ability to reach the
six- and seven-gate first-output sizes directly from inputs. They also
check that a beam's retained pools have distinct signatures. The
from-scratch generator receives only the DES output truth tables.

The frozen 16-restart, 12-trial configuration reached the following
results on the Mac. Counts of seeds are distinct sets of live
intermediate truth tables modulo complement.

| Box | Initial best selector seed | Directed best ctx / gates | Best using a split on all four outputs | Verified seeds | Selector seeds | All four outputs split | Generator CPU seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S2 | 70 / 35 | 48 / 24 | 24 gates | 316 | 303 | 59 | 41.79 |
| S8 | 66 / 33 | 52 / 26 | 27 gates | 268 | 252 | 11 | 25.56 |

The first-output beams contained 194 selector pools out of 226 for S2
and 23 out of 87 for S8. The additional constructed-selector pass for
difficult first outputs improved the best S8 from 27 to 26 gates. An
extra recursive four-LUT search for `b` under primary selectors
produced no smaller best in the four-restart comparison and was
dropped. The best S8 uses one Shannon output and three selector splits.
The remaining differences from Table 6 are two gates on S2 and three
on S8 for the smallest starts.

All 584 archived circuits also passed a separate scalar evaluation against the
DES lookup at every input. Across the 64 matched jobs, the four BSL64 starts at
each cap were S2 at 24/26/26/26 gates and S8 at 26/27/28/28 gates; all 64 seeds
passed the native CGP simulator on all 64 inputs.

## Matched Windows results

All 64 jobs finished at 900 CPU seconds each on the Ryzen 9 5900X.
Every BSL64 trial improved its start. The best S2 and S8 BSL64
results were ctx 44 / 22 gates and ctx 47 / 24 gates, both at cap 34.
The best non-incumbent S2 was Sovyn/JtR at ctx 41 / 21 gates under
cap 30. The best non-incumbent S8 was DLJD at ctx 41 / 22 gates
under cap 34. The 3576 frozen assembly and 3552 local-main
assembly retained their scores.

## Building and running the BSL64 generator

The standalone C11 generator in [`engine/bsl64/main.c`](../engine/bsl64/main.c)
can be built and invoked directly (passing the four 64-bit hex truth-table
columns of any DES S-box):

```sh
make -C engine bsl64      # macOS / Linux -> build/bsl64
make -C engine bsl64-win  # MinGW cross-build -> build/win/bsl64.exe

# Usage: bsl64 RESTARTS_PER_ORDER TRIALS_PER_OUTPUT SEED Y0_HEX Y1_HEX Y2_HEX Y3_HEX [CPU_SECONDS]
# Example (DES S1):
./build/bsl64 16 12 1 869d497a86e67619 b0c7871b497826bd 27e9d492609f1f29 917be9066f81b478 60
```

Each line emitted on stdout is either a self-verified `{"kind":"circuit", ...}`
JSON record or the final `{"kind":"cost", ...}` accounting summary. (The
historical pilot harness and raw intermediate archives are omitted from this
repository; the final CGP-optimized circuits produced downstream from BSL64
seeds are included in [`circuits/`](../circuits/README.md).)

## Eight-box timed runs

The generator accepts an optional final `CPU_SECONDS` argument.
It checks the process CPU clock between output-order stages and keeps
verified traces from the last partial restart.

The 15-minute run used 900 CPU seconds per S-box. The overnight run
used 24 Windows workers, three per box, in 180-CPU-second batches
with fresh RNG seeds. Each batch started from the six DES inputs,
retaining verified candidates in the archive.

The overnight run completed with all 24 lanes represented (about 25 CPU-h per box). The best selector seeds totaled
189 LUTs, down from 199 in the 900 CPU-second-per-box pilot. S2 and S8 reached 22
and 23 LUTs, and S3 reached 23. The retained archive contained 256
verified circuits per box.

### Overnight BSL64 alone vs CGP records

| Box | BSL64 alone, about 25 CPU-h (ctx / gates) | CGP record, 3512 set (ctx / gates) |
| --- | ---: | ---: |
| S1 | 56 / 28 | 44 / 23 |
| S2 | 44 / 22 | 39 / 20 |
| S3 | 46 / 23 | 39 / 20 |
| S4 | 40 / 20 | 28 / 15 |
| S5 | 50 / 25 | 43 / 22 |
| S6 | 48 / 24 | 42 / 22 |
| S7 | 48 / 24 | 41 / 21 |
| S8 | 46 / 23 | 35 / 18 |

Running BSL64 on its own for 100× longer (15 min to 25 h) went from 199
to 189 LUTs in total, but it stays 2–5 gates per box above the CGP
records. On DES, BSL64 is useful as a seed source, not as a replacement
for CGP. The [4-bit Sovyn-panel](https://doi.org/10.23939/csn2023.01.103)
comparison, where BSL64 beat short CGP
runs, involves optima of 5–8 LUTs and does not carry over.
