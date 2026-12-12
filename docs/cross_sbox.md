# Cross-S-box / cross-round savings: what was evaluated

*(Evaluated on the early 3832-LOP3 SAT-baseline set in `results/sat_baseline/`.)*

A survey of ideas how to reduce overall instruction count through optimizations on
a larger scale than just within a single S-Box.

Per round (cost model): 48 key XORs `a = B[E] ^ K` + S-box LOP3s + 32 state
accumulations `R = L ^ y`. SAT baseline: 48 + 177 + 32 − 3 fused = 254 (JtR 257).

## 1. Shared inputs between adjacent S-boxes: 0
Adjacent S-boxes share two E-duplicated B bits, but each copy is XORed with a
different key bit (every round key is 48 *distinct* key bits, checked for all
16 rounds), so the two S-box inputs are different values. No gate can be
shared; only the B register itself is shared (it already is).

## 2. Absorbing the key XOR into first-layer gates: break-even alone, a loss in context
An input's XOR disappears iff every gate that reads `a_i` depends on <= 1 other
wire (rewritten as `LOP3(B_i, K_i, w)`), and no gate reads two absorbed inputs.
- Existing circuits (ours and all 15 JtR variants): 0 absorbable inputs.
  Each input has 3-8 consumers, almost all 3-input.
- [SAT window resynthesis](../desboxes/resynth.py) with absorption constraints (`desboxes/keyxor.py`,
  8 × 400 CPU-s; dead-end outputs not shipped): the best result is a tie. Each
  absorbed XOR costs >= 1 extra gate. S2 and S4 reach *all 6* absorbed at
  exactly baseline cost (32, 27); S1, S6, S7 and S8 absorb 1-2 at a tie; S5 and S3
  never absorb without a loss. Total stays 254. All frontier circuits were
  verified over all 4096 (B, K) rows by `verify_physical`.
- In context (whole 16-round netlist, then `lutmap` map + eliminate): ties stay +0
  after mapping, but after state-XOR elimination they become losses (S2 full
  absorption +8, S4 +42, S6 +69 LOP3/iteration). Reason: elimination of
  `R = L ^ y` folds it into its key-XOR consumers as `LOP3(L, y, K)`, which
  needs the free slot of `B ^ K`. Absorbing K into the S-box takes that same
  slot, and folding R in is worth more.

## 3. Fusing round r's accumulation with round r+1's key XOR
This is the build → map → state-XOR elimination pipeline: `4112 → 4063 → 3832`
for the SAT baseline. Related conflict: output fusion (`*out = LOP3(*out, u, v)`) makes the
accumulation 3-input, which blocks eliminating that R, so per-S-box fusion
(model -48/iteration vs JtR) shows up as only -24 after elimination
(3856 vs 3832).

## 4. Joint scheduling across the 8 S-boxes
Not prototyped. ptxas reschedules the whole unrolled body, so source order
does not survive. Registers are dominated by the 64 B + key vectors, and
elimination's longer live ranges (r224/c2 variants) are the real register
lever, which the main thread is already tuning.

## Recommendation
Optimize S-boxes for the *in-context* objective instead: a whole-netlist
mapped + eliminated count per S-box choice (`desnet.build()` →
`lutmap.map_netlist()` → `lutmap.eliminate()` in
[`desboxes/desnet.py`](../desboxes/desnet.py) and
[`desboxes/lutmap.py`](../desboxes/lutmap.py), ~2 s per full set). Prefer
circuits whose outputs leave the accumulation 2-input (do not fuse) wherever
that unlocks R elimination, and weigh register pressure from elimination.
