# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""SAT-based window resynthesis for LOP3 circuits.

Repeatedly cut a small convex window (a few LOP3 gates) out of a circuit and
ask a SAT solver whether the window's outputs can be computed from its inputs
with fewer gates (or, under the accumulated cost model, whether an output
that feeds `out ^= x` can be made a 2-input function so it fuses into the
XOR). The window only has to agree with the original on input combinations
that actually occur over the 64 S-box rows; all other combinations are free
("satisfiability don't-cares"), which is where most of the wins come from.

Encoding (per window, r gates, T distinct care rows, m window inputs):
  * each gate has 3 ordered operand slots; slot s selects one earlier wire
    via variables sel[g][s][j], with slot indices strictly increasing;
  * v[g][s][t] is the value of slot s at row t, tied to the selected wire;
  * f[g][p] are the 8 LUT immediate bits; x[g][t] = f[g][v0 v1 v2];
  * each window output selects one wire (and, if every consumer is a LOP3, a
    polarity -- complements are absorbed into the consumers' immediates).
Clause count is O(r * (m + r) * T), so windows of ~7 gates are cheap.
"""

from __future__ import annotations

import heapq
import random
import time
from pathlib import Path
from dataclasses import dataclass, field

from pysat.solvers import Solver

from .circuit import NUM_INPUTS, Circuit, flip_operand, lop3_support

SOLVER = "cadical195"
SAT_STATS = {"sat": 0, "unsat": 0, "unknown": 0}


# ---------------------------------------------------------------------------
# Circuit normalization and structure helpers
# ---------------------------------------------------------------------------


def normalize(c: Circuit) -> Circuit:
    """Compact, and point every non-dependent operand slot at a dependent
    operand (or input 0), so that windows never see false dependencies."""
    c = c.compacted()
    out = Circuit()
    for n in c.nodes:
        refs = [n.a, n.b, n.c]
        dep = lop3_support(n.imm)
        eff = [r for r, d in zip(refs, dep) if d]
        fill = eff[0] if eff else 0
        out.add(*[r if d else fill for r, d in zip(refs, dep)], n.imm)
    out.outputs = list(c.outputs)
    return out.compacted()


def _operands(c: Circuit, n: int) -> tuple:
    node = c.nodes[n - NUM_INPUTS]
    return (node.a, node.b, node.c)


def _fanouts(c: Circuit) -> dict:
    fo = {i: set() for i in range(c.size)}
    for i, node in enumerate(c.nodes):
        for r in (node.a, node.b, node.c):
            fo[r].add(NUM_INPUTS + i)
    return fo


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


@dataclass
class Window:
    nodes: list  # gate ids inside the window
    inputs: list  # wire ids feeding the window
    outputs: list  # window gates used outside it (or circuit outputs)
    rows_in: list  # distinct input patterns, each a tuple of m bits
    rows_out: list  # matching output values, each a tuple of q bits
    allow_pol: list  # per output: may it be produced complemented?
    circuit_outputs: dict  # window output gate -> list of circuit output k
    fusion_ok: list  # per output: may a fusion be requested for it?

    # None retains the strict care set. Otherwise, bit v allows joint output
    # vector v (output o is bit o), intersected over equal input patterns.
    allowed: list[int] | None = None
    source: Circuit | None = field(default=None, repr=False, compare=False)


def make_window(c: Circuit, nodes: set, tt: list, *, odc=False) -> Window | None:
    fo = _fanouts(c)
    W = set(nodes)
    inputs = sorted({r for n in W for r in _operands(c, n)} - W)
    # Convexity: no window input may depend on a window node.
    seen, stack = set(), [i for i in inputs if i >= NUM_INPUTS]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if n in W:
            return None
        stack.extend(r for r in _operands(c, n) if r >= NUM_INPUTS)
    # Pad tiny frontiers with (unused) primary inputs so every gate has three
    # distinct operand candidates; primary inputs never depend on the window.
    for p in range(NUM_INPUTS):
        if len(inputs) >= 3:
            break
        if p not in inputs:
            inputs.append(p)
    inputs.sort()
    circ_out = {}
    for k, o in enumerate(c.outputs):
        if o in W:
            circ_out.setdefault(o, []).append(k)
    outputs = sorted(n for n in W if (fo[n] - W) or n in circ_out)
    rows = {}
    for t in range(64):
        key = tuple((tt[i] >> t) & 1 for i in inputs)
        val = tuple((tt[o] >> t) & 1 for o in outputs)
        if key in rows:
            assert rows[key] == val, "window is not a function of its inputs"
        else:
            rows[key] = val
    win = Window(
        nodes=sorted(W),
        inputs=inputs,
        outputs=outputs,
        rows_in=list(rows.keys()),
        rows_out=list(rows.values()),
        allow_pol=[o not in circ_out for o in outputs],
        circuit_outputs=circ_out,
        # Fusion is only achievable for a gate that drives exactly one circuit
        # output and has no consumers outside the window.
        fusion_ok=[
            o in circ_out and len(circ_out[o]) == 1 and not (fo[o] - W) for o in outputs
        ],
    )

    if odc:
        from .odc import output_relation
        win.allowed = output_relation(c, win, tt)
        win.source = c
    return win


def random_window(c: Circuit, rng: random.Random, size: int, max_inputs: int, tt: list):
    gates = list(range(NUM_INPUTS, c.size))
    if not gates:
        return None
    fo = _fanouts(c)
    W = {rng.choice(gates)}
    while len(W) < size:
        fanin = sorted({r for n in W for r in _operands(c, n) if r >= NUM_INPUTS} - W)
        fanout = sorted({f for n in W for f in fo[n]} - W)
        pool = fanin if fanin and (not fanout or rng.random() < 0.7) else fanout
        if not pool:
            break
        W.add(rng.choice(pool))
    win = make_window(c, W, tt)
    if win is None or not 3 <= len(win.inputs) <= max_inputs:
        return None
    return win


# ---------------------------------------------------------------------------
# Exact synthesis of a window
# ---------------------------------------------------------------------------


class _Pool:
    def __init__(self):
        self.top = 0

    def new(self) -> int:
        self.top += 1
        return self.top


def synthesize(
    win: Window,
    r: int,
    fuse: set = frozenset(),
    conf_budget: int = 20000,
    rng: random.Random | None = None,
    absorb: set = frozenset(),
    solver: str = SOLVER,
    compact: bool = True,
    telemetry: dict | None = None,
    certificate: str | None = None,
):
    """Find r LOP3 gates computing the window outputs on its care rows.

    `fuse` is a set of window-output indices that must be produced by a gate
    depending on at most 2 operands and used by nothing else (so the circuit
    output it drives fuses into `out ^= x`).

    `absorb` is a set of window-input indices (primary S-box inputs) whose
    key XOR must stay absorbable: a gate selecting one of them must ignore
    another slot and read no second absorbed input, and no window output may
    be such an input (its outside consumers would then read it directly).

    Returns (gates, outmap) on success, False if UNSAT, None if out of budget.
    gates[i] = ((j0, j1, j2), imm) with j indexing [inputs..., gates...];
    outmap[o] = (j, polarity).

    compact enables linear selector AMOs and free-complement symmetry
    breaking. Set it false to reproduce the original encoding. telemetry
    records encoding and solving separately. certificate emits DIMACS and
    DRAT only for a completed UNSAT query (requires a proof-capable solver).
    """
    if win.allowed is not None:
        raise ValueError("ODC windows require topo_exact.Session")
    started = time.monotonic()
    m, T, q = len(win.inputs), len(win.rows_in), len(win.outputs)
    if m < 3 and r > 0:
        return None
    P = _Pool()
    cls = []
    sel = [[[P.new() for _ in range(m + i)] for _ in range(3)] for i in range(r)]
    x = [[P.new() for _ in range(T)] for _ in range(r)]
    f = [[P.new() for _ in range(8)] for _ in range(r)]
    v = [[[P.new() for _ in range(T)] for _ in range(3)] for _ in range(r)]

    def at_most_one(lits):
        if not compact or len(lits) < 6:
            cls.extend([-a, -b] for i, a in enumerate(lits) for b in lits[:i])
            return
        # Sinz sequential AMO: linear clauses rather than pairwise quadratic.
        prev = None
        for a in lits[:-1]:
            nxt = P.new()
            cls.append([-a, nxt])
            if prev is not None:
                cls.extend(([-prev, nxt], [-a, -prev]))
            prev = nxt
        cls.append([-lits[-1], -prev])

    def wire_val(j, t):
        """(constant bit, None) for an input, (None, literal) for a gate."""
        if j < m:
            return win.rows_in[t][j], None
        return None, x[j - m][t]

    for i in range(r):
        n = m + i
        for s in range(3):
            cls.append(sel[i][s][:])  # at least one
            at_most_one(sel[i][s])
        for a, b in ((0, 1), (1, 2)):  # strictly increasing slots
            for j in range(n):
                for k in range(j + 1):
                    cls.append([-sel[i][a][j], -sel[i][b][k]])
        for s in range(3):
            for j in range(n):
                sv = sel[i][s][j]
                for t in range(T):
                    const, lit = wire_val(j, t)
                    if lit is None:
                        cls.append([-sv, v[i][s][t] if const else -v[i][s][t]])
                    else:
                        cls.append([-sv, -lit, v[i][s][t]])
                        cls.append([-sv, lit, -v[i][s][t]])
        for t in range(T):
            for p in range(8):
                guard = [
                    -v[i][s][t] if (p >> (2 - s)) & 1 else v[i][s][t] for s in range(3)
                ]
                cls.append(guard + [-x[i][t], f[i][p]])
                cls.append(guard + [x[i][t], -f[i][p]])

    # Symmetry breaking: consecutive gates have non-decreasing last-slot
    # operand index (implied by the standard co-lexicographic gate order, so
    # it never excludes every optimal solution).
    for i in range(r - 1):
        n = m + i
        for j in range(n):
            for k in range(j):
                cls.append([-sel[i][2][j], -sel[i + 1][2][k]])

    # Window outputs.
    cand = []  # cand[o] = list of (var, j, pol)
    for o in range(q):
        opts = []
        pols = (0, 1) if win.allow_pol[o] else (0,)
        js = range(m, m + r) if o in fuse else range(m + r)
        for j in js:
            if j in absorb:
                continue
            for pol in pols:
                var = P.new()
                opts.append((var, j, pol))
                for t in range(T):
                    want = win.rows_out[t][o] ^ pol
                    const, lit = wire_val(j, t)
                    if lit is None:
                        if const != want:
                            cls.append([-var])
                            break
                    else:
                        cls.append([-var, lit if want else -lit])
        cls.append([o_[0] for o_ in opts])
        at_most_one([opt[0] for opt in opts])
        cand.append(opts)

    if compact:
        # Complementing an internal wire is free: complement its LUT and
        # flip the corresponding input of every consumer. Fix that symmetry
        # unless the gate directly drives an output with fixed polarity.
        for i in range(r):
            fixed = [var for o, opts in enumerate(cand) if not win.allow_pol[o]
                     for var, j, pol in opts if j == m+i and pol == 0]
            cls.append([-f[i][0]] + fixed)

    # Every gate must be used (by a later gate or as a window output).
    for i in range(r):
        users = [sel[i2][s][m + i] for i2 in range(i + 1, r) for s in range(3)]
        users += [var for opts in cand for var, j, _ in opts if j == m + i]
        cls.append(users)

    # ind[g][s]: gate g's function ignores slot s.
    ind = {}

    def ignores(g):
        if g not in ind:
            ind[g] = [P.new() for _ in range(3)]
            for s in range(3):
                mask = 4 >> s
                for p in range(8):
                    if not p & mask:
                        cls.append([-ind[g][s], -f[g][p], f[g][p | mask]])
                        cls.append([-ind[g][s], f[g][p], -f[g][p | mask]])
        return ind[g]

    # Key-XOR absorption: a gate reading an absorbed input is LOP3(B, K, w).
    absorb = sorted(j for j in absorb if j < m)
    for i in range(r):
        if not absorb:
            break
        ig = ignores(i)
        for s in range(3):
            for j in absorb:
                cls.append([-sel[i][s][j]] + [ig[s2] for s2 in range(3) if s2 != s])
                for s2 in range(s + 1, 3):
                    for j2 in absorb:
                        cls.append([-sel[i][s][j], -sel[i][s2][j2]])

    # Fusion: the gate chosen for a fused output depends on <= 2 slots and
    # has no other use.
    for o in fuse:
        for var, j, _ in cand[o]:
            g = j - m
            cls.append([-var] + ignores(g))
            for i2 in range(g + 1, r):
                for s in range(3):
                    cls.append([-var, -sel[i2][s][j]])
            for o2 in range(q):
                if o2 != o:
                    for var2, j2, _ in cand[o2]:
                        if j2 == j:
                            cls.append([-var, -var2])

    encoded = time.monotonic()
    with Solver(name=solver, bootstrap_with=cls, with_proof=certificate is not None) as S:
        if rng is not None:
            try:
                S.set_phases([v_ if rng.random() < 0.5 else -v_ for v_ in range(1, P.top + 1)])
            except NotImplementedError:
                pass
        S.conf_budget(conf_budget)
        res = S.solve_limited()
        if telemetry is not None:
            telemetry.update(variables=P.top, clauses=len(cls), rows=T,
                             encode_seconds=encoded-started,
                             solve_seconds=time.monotonic()-encoded,
                             **S.accum_stats())
        if res is False and certificate is not None:
            path = Path(certificate)
            path.parent.mkdir(parents=True, exist_ok=True)
            cnf_tmp = path.with_suffix('.cnf.tmp')
            drat_tmp = path.with_suffix('.drat.tmp')
            cnf_tmp.write_text(
                f'p cnf {P.top} {len(cls)}\n' +
                ''.join(' '.join(map(str, c)) + ' 0\n' for c in cls))
            drat_tmp.write_text('\n'.join(S.get_proof()) + '\n')
            cnf_tmp.replace(path.with_suffix('.cnf'))
            drat_tmp.replace(path.with_suffix('.drat'))
        SAT_STATS["sat" if res else "unsat" if res is False else "unknown"] += 1
        if res is None:
            return None
        if res is False:
            return False
        model = set(l for l in S.get_model() if l > 0)

    gates = []
    for i in range(r):
        js = tuple(next(j for j in range(m + i) if sel[i][s][j] in model) for s in range(3))
        imm = sum(1 << p for p in range(8) if f[i][p] in model)
        gates.append((js, imm))
    outmap = []
    for o in range(q):
        var, j, pol = next(c_ for c_ in cand[o] if c_[0] in model)
        outmap.append((j, pol))
    return gates, outmap


# ---------------------------------------------------------------------------
# Splicing a synthesized window back into the circuit
# ---------------------------------------------------------------------------


def splice(c: Circuit, win: Window, gates: list, outmap: list) -> Circuit:
    W = set(win.nodes)
    local = [("old", i) for i in win.inputs] + [("new", i) for i in range(len(gates))]
    repl = {wo: (local[j], pol) for wo, (j, pol) in zip(win.outputs, outmap)}
    base = min(W)
    items = {}  # key -> (operand keys, imm, priority)
    for i, (js, imm) in enumerate(gates):
        items[("new", i)] = ([local[j] for j in js], imm, base - 0.5 + i * 1e-3)
    for i, node in enumerate(c.nodes):
        nid = NUM_INPUTS + i
        if nid in W:
            continue
        ops, imm = [], node.imm
        for s, ref in enumerate((node.a, node.b, node.c)):
            if ref in W:
                key, pol = repl[ref]
                if pol:
                    imm = flip_operand(imm, s)
                ops.append(key)
            else:
                ops.append(("old", ref))
        items[("old", nid)] = (ops, imm, nid)
    outs = []
    for o in c.outputs:
        if o in W:
            key, pol = repl[o]
            assert pol == 0
            outs.append(key)
        else:
            outs.append(("old", o))

    def is_gate(key):
        return key in items

    indeg = {k: sum(1 for op in set(items[k][0]) if is_gate(op)) for k in items}
    users = {k: [] for k in items}
    for k, (ops, _, _) in items.items():
        for op in set(ops):
            if is_gate(op):
                users[op].append(k)
    heap = [(items[k][2], str(k), k) for k in items if indeg[k] == 0]
    heapq.heapify(heap)
    ids = {("old", i): i for i in range(NUM_INPUTS)}
    out = Circuit()
    while heap:
        _, _, k = heapq.heappop(heap)
        ops, imm, _ = items[k]
        ids[k] = out.add(*[ids[op] for op in ops], imm)
        for u in users[k]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(heap, (items[u][2], str(u), u))
    if len(ids) != len(items) + NUM_INPUTS:
        raise RuntimeError("cycle while splicing window")
    out.outputs = [ids[k] for k in outs]
    return normalize(out)


# ---------------------------------------------------------------------------
# Optimization loop
# ---------------------------------------------------------------------------


_PEAK_CACHE: dict = {}


class Score:
    """(ops, minimum achievable peak live over all instruction orders, depth),
    compared lexicographically. The peak needs an exact scheduling search, so
    it is computed only when a comparison or caller actually needs it, and
    cached per circuit."""

    __slots__ = ("ops", "depth", "_c", "_fuse", "_peak")

    def __init__(self, c: Circuit, objective: str):
        self._fuse = objective in ("acc", "ctx")
        if objective == "ctx":
            # In-context cost in half-ops: inside the whole unrolled iteration,
            # an unfused output's state XOR is eliminated every other round
            # (folded into the next key XOR), so a fusion saves only half an
            # op per round, while a LUT saves a whole one. Matches the
            # desnet+lutmap total exactly: 16*(10*8 + sum(LUT)) - 8*sum(4+fus).
            self.ops = 2 * c.lut_count() - sum(c.fusable_outputs())
        else:
            self.ops = c.acc_count() if self._fuse else c.lut_count()
        self.depth = c.depth()
        self._c = c
        self._peak = None

    @property
    def peak(self) -> int:
        if self._peak is None:
            from .schedule import min_peak_order

            key = (tuple(self._c.nodes), tuple(self._c.outputs), self._fuse)
            if key not in _PEAK_CACHE:
                if len(_PEAK_CACHE) > 4096:
                    _PEAK_CACHE.clear()
                _PEAK_CACHE[key] = min_peak_order(self._c, fuse=self._fuse, seconds=2.0)[1]
            self._peak = _PEAK_CACHE[key]
        return self._peak

    def astuple(self) -> tuple:
        return (self.ops, self.peak, self.depth)

    def __iter__(self):
        return iter(self.astuple())

    def __getitem__(self, i):
        return self.ops if i == 0 else self.astuple()[i]

    def __lt__(self, other: "Score") -> bool:
        if self.ops != other.ops:
            return self.ops < other.ops
        return (self.peak, self.depth) < (other.peak, other.depth)

    def __eq__(self, other) -> bool:
        return isinstance(other, Score) and self.astuple() == other.astuple()

    def __repr__(self) -> str:
        return repr(self.astuple())


def score(c: Circuit, objective: str) -> Score:
    """(ops, minimum achievable peak live over all instruction orders, depth)."""
    return Score(c, objective)


def schedule(c: Circuit, objective: str) -> Circuit:
    """Reorder c's instructions for minimum peak live registers."""
    from .schedule import min_peak_order

    return min_peak_order(c, fuse=objective in ("acc", "ctx"), seconds=30.0)[0]


def optimize(
    c: Circuit,
    sbox: int,
    seconds: float,
    rng: random.Random,
    objective: str = "acc",
    max_window: int = 7,
    max_inputs: int = 9,
    conf_budget: int = 20000,
    plateau_prob: float = 0.3,
    restart_after: int = 400,
    log=print,
) -> Circuit:
    """Window-resynthesis local search. Returns the best circuit found."""
    cur = normalize(c)
    assert cur.verify(sbox)
    best = cur
    stale = 0
    deadline = time.monotonic() + seconds
    stats = {"windows": 0, "improve": 0, "plateau": 0, "fuse": 0}
    while time.monotonic() < deadline:
        tt = cur.simulate()
        win = random_window(cur, rng, rng.randint(1, max_window), max_inputs, tt)
        if win is None:
            continue
        stats["windows"] += 1
        k = len(win.nodes)
        s_cur = score(cur, objective)
        new = None

        def consider(sol):
            nonlocal new
            c2 = splice(cur, win, *sol)
            if not c2.verify(sbox):
                raise RuntimeError("resynthesis produced an incorrect circuit")
            if new is None or score(c2, objective) < score(new, objective):
                new = c2

        # 1. Fewer gates (down to zero). Every feasible size is scored, since
        #    the smallest one can lose a fusion and cost more overall.
        for r in range(k - 1, -1, -1):
            sol = synthesize(win, r, conf_budget=conf_budget)
            if not sol:
                break
            consider(sol)
        improved = new is not None and score(new, objective)[0] < s_cur[0]
        # 2. Same gates, but fuse a circuit output into its accumulation XOR.
        if not improved and objective in ("acc", "ctx"):
            fus = cur.fusable_outputs()
            want = [
                o_idx
                for o_idx, g in enumerate(win.outputs)
                if win.fusion_ok[o_idx] and not fus[win.circuit_outputs[g][0]]
            ]
            if want:
                o_idx = rng.choice(want)
                sol = synthesize(win, k, fuse={o_idx}, conf_budget=conf_budget)
                if sol:
                    consider(sol)
            improved = new is not None and score(new, objective)[0] < s_cur[0]
        # 3. Plateau move: a random different same-size implementation.
        if not improved and new is None and rng.random() < plateau_prob:
            sol = synthesize(win, k, conf_budget=conf_budget, rng=rng)
            if sol:
                consider(sol)
        if new is None:
            stale += 1
        else:
            s_new = score(new, objective)
            if s_new[0] < s_cur[0]:
                stats["improve"] += 1
                if objective in ("acc", "ctx") and new.acc_count() < cur.acc_count() and new.lut_count() >= cur.lut_count():
                    stats["fuse"] += 1
                cur, stale = new, 0
            elif s_new[0] == s_cur[0]:
                stats["plateau"] += 1
                cur = new
                stale += 1
            else:
                stale += 1
        if score(cur, objective) < score(best, objective):
            best = cur
            log(f"  S{sbox + 1}: {objective} cost {score(best, objective)}  (luts {best.lut_count()}, acc {best.acc_count()})")
        if stale >= restart_after:
            cur, stale = best, 0
    log(f"  S{sbox + 1}: done {stats}")
    best = schedule(best, objective)
    assert best.verify(sbox)
    return best
