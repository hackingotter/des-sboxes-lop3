# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Topology-family (fence) exact synthesis of LOP3 windows.

The search for an r-gate replacement of a window (see resynth.Window) is
split by the *fence* of the candidate circuit, after Haaswijk, Soeken,
Mishchenko and De Micheli, "SAT-based exact synthesis: encodings, topology
families, and parallelism" (IEEE TCAD 2020).

Encoding. ``Encoder`` reproduces resynth.synthesize(compact=True): three
strictly increasing operand slots per gate selecting from [inputs..., earlier
gates...], eight free LUT bits, per-row value variables, window outputs with
optional polarity, every gate used, Sinz at-most-one, consecutive gates with
non-decreasing last-slot operand, and complement normalisation (LUT bit 0
false unless the gate directly drives a fixed-polarity output). Rows are
added incrementally, so one solver instance runs a CEGIS loop on a subset of
care rows (UNSAT on a subset implies UNSAT on all rows; every SAT model is
checked on all rows before it is returned).

Optional extra symmetry breaking (``ignored_inputs``): an operand slot that
the gate's LUT ignores must read a window input, never a gate. Sound when the
window has >= 3 inputs (always true, make_window pads): move the real gate
operands of any gate into the last slots, fill the ignored slots with
distinct unused inputs and permute the immediate.

Fences. Every circuit has a unique level profile: level(g) = 1 + max level of
the gates g reads (inputs are level 0). Sorting gates by (level, last-slot
operand) is a valid order satisfying the encoding's own last-slot rule (a
level-l gate reads a level-(l-1) gate, whose index exceeds every operand of
any level-(l-1) gate), so each solution has exactly one fence
(n_1, ..., n_L), a composition of r. In the encoding, fixing the fence is a
set of *negative unit literals only*:

  * a gate never reads a gate on its own or a higher level;
  * a gate on level l >= 2 must read some level l-1 gate; since slots are
    strictly increasing and gates are numbered after inputs, this is exactly
    "its last slot selects a gate on level l-1", i.e. forbid all lower
    last-slot choices.

So a fence is an assumption cube over the verified encoding, and the cubes
partition the solution space. Pruning (sound):

  * top-level gates have no gate consumers, so each must be a window output:
    n_L <= q;
  * every gate on level l < L is read by a higher gate or is an output:
    n_l <= 3 * (n_{l+1} + ... + n_L) + q.

All fences UNSAT <=> the window has no r-gate realisation (r >= 1).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

from pysat.solvers import Solver

from .large_search import mismatches, packed
from .resynth import Window

SOLVER = "cadical195"


class Encoder:
    """Exact care-set window encoding.

    ``min_fusable=k`` requires k distinct eligible window outputs to select
    new gates with <=2 essential slots, no effective internal consumers, and
    no other boundary alias. This counts fusion certificates, not arbitrary
    binary internal gates. Use make_window on a normalized circuit. Splicing
    normalizes ignored slots; certificates then imply actual fusable outputs.
    Existing fusable outputs outside the window are preserved. Certificates
    deliberately exclude bypass outputs selecting frontier wires: UNSAT is
    only about new-gate fusion, not every possible contextual optimization.
    """
    def __init__(self, win: Window, r: int, ignored_inputs: bool = True, lex: bool = True,
                 min_fusable: int | None = None):
        self.win, self.r = win, r
        m, q = len(win.inputs), len(win.outputs)
        self.m, self.q = m, q
        if m < 3:
            raise ValueError("windows need >= 3 inputs (make_window pads)")
        self.top = 0
        cls = []
        self.sel = sel = [[[self.new() for _ in range(m + i)] for _ in range(3)] for i in range(r)]
        self.f = f = [[self.new() for _ in range(8)] for _ in range(r)]

        def amo(lits):
            if len(lits) < 6:
                cls.extend([-a, -b] for i, a in enumerate(lits) for b in lits[:i])
                return
            prev = None
            for a in lits[:-1]:
                nxt = self.new()
                cls.append([-a, nxt])
                if prev is not None:
                    cls.extend(([-prev, nxt], [-a, -prev]))
                prev = nxt
            cls.append([-lits[-1], -prev])

        for i in range(r):
            n = m + i
            for s in range(3):
                cls.append(sel[i][s][:])
                amo(sel[i][s])
            for a, b in ((0, 1), (1, 2)):
                for j in range(n):
                    for k in range(j + 1):
                        cls.append([-sel[i][a][j], -sel[i][b][k]])
        for i in range(r - 1):
            for j in range(m + i):
                for k in range(j):
                    cls.append([-sel[i][2][j], -sel[i + 1][2][k]])

        self.cand = cand = []
        for o in range(q):
            pols = (0, 1) if win.allow_pol[o] else (0,)
            opts = [(self.new(), j, pol) for j in range(m + r) for pol in pols]
            # An input wire is a constant per row; rule it out up front.
            keep = []
            for var, j, pol in opts:
                if win.allowed is None and j < m and any(win.rows_in[t][j] != win.rows_out[t][o] ^ pol
                                 for t in range(len(win.rows_in))):
                    cls.append([-var])
                else:
                    keep.append((var, j, pol))
            cls.append([v_ for v_, _, _ in opts])
            amo([v_ for v_, _, _ in opts])
            cand.append(opts)

        for i in range(r):
            fixed = [var for o, opts in enumerate(cand) if not win.allow_pol[o]
                     for var, j, pol in opts if j == m + i and pol == 0]
            cls.append([-f[i][0]] + fixed)

        for i in range(r):
            users = [sel[i2][s][m + i] for i2 in range(i + 1, r) for s in range(3)]
            users += [var for opts in cand for var, j, _ in opts if j == m + i]
            cls.append(users)

        if ignored_inputs:
            # dep[i][s] -> LUT i depends on slot s; reading a gate needs dep.
            for i in range(r):
                for s in range(3):
                    mask = 4 >> s
                    ds = []
                    for p in range(8):
                        if p & mask:
                            continue
                        d = self.new()
                        ds.append(d)
                        cls.append([-d, f[i][p], f[i][p | mask]])
                        cls.append([-d, -f[i][p], -f[i][p | mask]])
                    for j in range(m, m + i):
                        cls.append([-sel[i][s][j]] + ds)
        if lex:
            # Consecutive gates: (s2, s1, s0, imm) lexicographically
            # non-decreasing. e_k only ever needs to be true when the prefix
            # is equal, so spurious truth merely restricts the solver.
            for a in range(r - 1):
                b, n = a + 1, m + a
                e2 = self.new()
                for j in range(n):
                    cls.append([-sel[a][2][j], -sel[b][2][j], e2])
                prev = e2
                for s_ in (1, 0):
                    for k in range(n):
                        cls.extend([-prev, -sel[a][s_][k], -sel[b][s_][k2]] for k2 in range(k))
                    e = self.new()
                    for k in range(n):
                        cls.append([-prev, -sel[a][s_][k], -sel[b][s_][k], e])
                    prev = e
                for p in range(7, -1, -1):
                    cls.append([-prev, -f[a][p], f[b][p]])
                    if p:
                        e = self.new()
                        cls.append([-prev, -f[a][p], -f[b][p], e])
                        cls.append([-prev, f[a][p], f[b][p], e])
                        prev = e
        self.fusion = []
        if min_fusable is not None:
            if min_fusable < 0:
                raise ValueError("min_fusable must be nonnegative")
            # Exact slot independence: ig <=> all four paired LUT bits equal.
            ignores = []
            for i in range(r):
                igs = []
                for s in range(3):
                    mask = 4 >> s
                    ig = self.new()
                    eqs = []
                    for p in range(8):
                        if p & mask:
                            continue
                        a, b, eq = f[i][p], f[i][p | mask], self.new()
                        cls.extend(([-eq, -a, b], [-eq, a, -b],
                                    [eq, a, b], [eq, -a, -b]))
                        cls.append([-ig, eq])
                        eqs.append(eq)
                    cls.append([ig] + [-eq for eq in eqs])
                    igs.append(ig)
                ignores.append(igs)
            # Witness per eligible output, not per arbitrary internal gate.
            # Other boundary aliases count as uses: they have outside consumers.
            for o, eligible in enumerate(win.fusion_ok):
                if not eligible:
                    continue
                witness = self.new()
                self.fusion.append(witness)
                for var, j, _ in cand[o]:
                    if j < m:
                        cls.append([-witness, -var])
                        continue
                    g = j - m
                    cls.append([-witness, -var] + ignores[g])
                    for i2 in range(g + 1, r):
                        for s in range(3):
                            cls.append([-witness, -var, -sel[i2][s][j], ignores[i2][s]])
                    for o2, opts in enumerate(cand):
                        if o2 != o:
                            for var2, j2, _ in opts:
                                if j2 == j:
                                    cls.append([-witness, -var, -var2])
            from pysat.card import CardEnc
            if min_fusable > len(self.fusion):
                cls.append([])
            else:
                bound = CardEnc.atleast(self.fusion, bound=min_fusable, top_id=self.top)
                cls.extend(bound.clauses)
                self.top = max(self.top, bound.nv)
        self.base = cls
        self.rows: list[int] = []

    def new(self) -> int:
        self.top += 1
        return self.top

    def row_clauses(self, t: int) -> list:
        """Clauses binding care row t (new value variables)."""
        win, m, r = self.win, self.m, self.r
        sel, f = self.sel, self.f
        cls = []
        x = [self.new() for _ in range(r)]
        for i in range(r):
            v = [self.new() for _ in range(3)]
            for s in range(3):
                for j in range(m + i):
                    sv = sel[i][s][j]
                    if j < m:
                        cls.append([-sv, v[s] if win.rows_in[t][j] else -v[s]])
                    else:
                        lit = x[j - m]
                        cls.append([-sv, -lit, v[s]])
                        cls.append([-sv, lit, -v[s]])
            for p in range(8):
                guard = [-v[s] if (p >> (2 - s)) & 1 else v[s] for s in range(3)]
                cls.append(guard + [-x[i], f[i][p]])
                cls.append(guard + [x[i], -f[i][p]])
        if win.allowed is not None:
            # Actual boundary values, after the optional output complement.
            y = [self.new() for _ in self.cand]
            for o, opts in enumerate(self.cand):
                for var, j, pol in opts:
                    if j < m:
                        cls.append([-var, y[o] if win.rows_in[t][j] ^ pol else -y[o]])
                    else:
                        lit = -x[j - m] if pol else x[j - m]
                        cls.extend(([-var, -y[o], lit], [-var, y[o], -lit]))
            from .odc import relation_clauses
            cls.extend(relation_clauses(win.allowed[t], y, self.new))
            self.rows.append(t)
            return cls
        for o, opts in enumerate(self.cand):
            for var, j, pol in opts:
                if j >= m:
                    want = win.rows_out[t][o] ^ pol
                    lit = x[j - m]
                    cls.append([-var, lit if want else -lit])
        self.rows.append(t)
        return cls

    def write_dimacs(self, path, rows=None):
        """Export a fresh encoder, with all care rows by default.

        Returns the clauses as well, so an external model can be checked
        against the exact exported formula before decoding it.
        """
        if self.rows:
            raise ValueError("DIMACS export requires a fresh Encoder")
        from pysat.formula import CNF
        clauses = list(self.base)
        for t in range(len(self.win.rows_in)) if rows is None else rows:
            clauses.extend(self.row_clauses(t))
        CNF(from_clauses=clauses).to_file(str(path))
        return clauses

    def decode(self, model) -> tuple:
        pos = set(l for l in model if l > 0)
        m = self.m
        gates = []
        for i in range(self.r):
            js = tuple(next(j for j in range(m + i) if self.sel[i][s][j] in pos) for s in range(3))
            imm = sum(1 << p for p in range(8) if self.f[i][p] in pos)
            gates.append((js, imm))
        outmap = [next((j, pol) for var, j, pol in opts if var in pos) for opts in self.cand]
        return gates, outmap

    def fence_assumptions(self, fence, cone_lb=None) -> list:
        """Negative literals fixing the fence. With cone_lb (per output, a
        lower bound on the gates needed to compute it alone), outputs may not
        select a gate whose largest possible cone in this fence is smaller."""
        m, sel = self.m, self.sel
        lits = []
        if cone_lb is not None:
            caps = max_cones(fence)
            for o, opts in enumerate(self.cand):
                lits.extend(-var for var, j, _ in opts
                            if j >= m and caps[j - m] < cone_lb[o])
        start = 0
        prev = None
        for size in fence:
            for i in range(start, start + size):
                for s in range(3):
                    lits.extend(-sel[i][s][m + j] for j in range(start, i))
                if prev is None:
                    lits.extend(-sel[i][2][m + j] for j in range(i))
                else:
                    lits.extend(-sel[i][2][j] for j in range(m + prev))
            prev, start = start, start + size
        assert start == self.r
        return lits


# ---------------------------------------------------------------------------
# Fences
# ---------------------------------------------------------------------------


def compositions(r: int):
    if r == 0:
        yield ()
        return
    for first in range(1, r + 1):
        for rest in compositions(r - first):
            yield (first,) + rest


def fences(r: int, q: int) -> list:
    out = []
    for comp in compositions(r):
        if comp[-1] > q:
            continue
        ok, above = True, 0
        for l in range(len(comp) - 1, -1, -1):
            if l < len(comp) - 1 and comp[l] > 3 * above + q:
                ok = False
                break
            above += comp[l]
        if ok:
            out.append(comp)
    return out


def max_cones(fence) -> list:
    """Per gate (fence order), an upper bound on its cone size (gates,
    itself included): at most 3^d cone gates sit at distance d, and a gate on
    level l' is at distance <= l - l' from a level-l gate."""
    caps = []
    for l, n in enumerate(fence):
        used, best = 0, 1
        for l2 in range(l - 1, -1, -1):
            room = (3 ** (l - l2 + 1) - 3) // 2 - used
            take = min(fence[l2], room)
            used += take
        caps.extend([1 + used] * n)
    return caps


def fence_ok(fence, cone_lb) -> bool:
    """Every output has some gate with a large enough cone (an output
    equal to a wire needs cone_lb 0)."""
    top = max(max_cones(fence))
    return all(c <= top for c in cone_lb)


def output_lower_bounds(win, cap=5, timeout=None, **kw) -> list:
    """Per window output: the exact single-output gate count on the care
    set if it is < cap, else cap (a lower bound). 0 = equals an input."""
    from dataclasses import replace
    if win.allowed is not None:
        raise ValueError("strict single-output bounds are invalid for joint ODCs")
    out = []
    for o in range(len(win.outputs)):
        rows = {}
        for ri, ro in zip(win.rows_in, win.rows_out):
            rows[ri] = (ro[o],)
        sub = replace(win, outputs=[win.outputs[o]], rows_in=list(rows),
                      rows_out=list(rows.values()), allow_pol=[win.allow_pol[o]],
                      fusion_ok=[False])
        col = [v[0] for v in rows.values()]
        lb = None
        for j in range(len(win.inputs)):
            colj = [ri[j] for ri in rows]
            if colj == col or (win.allow_pol[o] and all(a != b for a, b in zip(colj, col))):
                lb = 0
                break
        r = 1
        while lb is None and r < cap:
            st, _, _ = solve_sequential(sub, r, timeout=timeout, **kw)
            if st == "sat":
                lb = r
            elif st == "timeout":
                lb = r  # proven: all sizes below r are UNSAT
            r += 1
        out.append(cap if lb is None else lb)
    return out


def _gate_key(D, m_big=1 << 20):
    """Last-slot-first operand tuple with input slots as None."""
    ds = sorted(D, reverse=True)
    return tuple(ds) + (None,) * (3 - len(ds))


def _key_le_possible(a, b) -> bool:
    """Can (s2, s1, s0) of gate a be lex <= that of gate b, given only which
    slots read which gates (None = some input; inputs < gates)?"""
    for x, y in zip(a, b):
        if x is None and y is None:
            return True  # decided by the SAT solver
        if x is None:
            return True
        if y is None:
            return False
        if x != y:
            return x < y
    return True


def dags(r: int, q: int, limit: int | None = None):
    """Gate-to-gate skeletons: D[i] = set of earlier gates gate i reads
    (each a real dependency, |D[i]| <= 3). Pruned: consecutive gates must
    admit the lex rule; at most q sinks (each sink must be an output); a
    gate with no consumer so far must still be consumable by later gates."""
    out = []
    D = []
    used = []

    def rec(i, sinks_closed):
        if limit is not None and len(out) >= limit:
            return
        if i == r:
            sinks = sum(1 for g in range(r) if not used[g])
            if sinks <= q:
                out.append(tuple(tuple(sorted(d)) for d in D))
            return
        # Gates that can no longer get a consumer beyond what is left: the
        # remaining r - i gates offer at most 3 (r - i) slots.
        open_ = sum(1 for g in range(i) if not used[g])
        if open_ - 3 * (r - i) > q:
            return
        from itertools import combinations
        for k in range(0, min(3, i) + 1):
            for d in combinations(range(i), k):
                if D and not _key_le_possible(_gate_key(D[-1]), _gate_key(d)):
                    continue
                newly = [g for g in d if not used[g]]
                for g in newly:
                    used[g] = True
                D.append(d)
                used.append(False)
                rec(i + 1, sinks_closed)
                D.pop()
                used.pop()
                for g in newly:
                    used[g] = False

    rec(0, 0)
    return out


def dag_assumptions(enc, D) -> list:
    m, sel = enc.m, enc.sel
    lits = []
    for i, d in enumerate(D):
        k = len(d)
        for s in range(3 - k):
            lits.extend(-sel[i][s][j] for j in range(m, m + i))
        for s, g in zip(range(3 - k, 3), sorted(d)):
            lits.append(sel[i][s][m + g])
    return lits


def fence_of(gates: list, m: int) -> tuple:
    """Level profile of a solution in encoding order (for tests)."""
    lev = []
    for js, _ in gates:
        lev.append(1 + max((lev[j - m] for j in js if j >= m), default=0))
    prof = [0] * max(lev, default=0)
    for l in lev:
        prof[l - 1] += 1
    return tuple(prof)


# ---------------------------------------------------------------------------
# Solving: one incremental CEGIS solver per (worker, window)
# ---------------------------------------------------------------------------


class Session:
    """Incremental solver for one window and size; solves fence cubes."""

    def __init__(self, win, r, *, initial_rows=8, ignored_inputs=True,
                 lex=True, solver=SOLVER, all_rows=False, min_fusable=None):
        self.win, self.r = win, r
        self.chunk = 20000
        self.enc = Encoder(win, r, ignored_inputs=ignored_inputs, lex=lex,
                           min_fusable=min_fusable)
        self.S = Solver(name=solver, bootstrap_with=self.enc.base)
        self.n = len(win.rows_in)
        self.ins = packed(win.rows_in, len(win.inputs))
        self.want = packed(win.rows_out, len(win.outputs))
        if all_rows:
            ids = range(self.n)
        else:
            ids = sorted(set(range(0, self.n, max(1, self.n // initial_rows))))
        for t in ids:
            self._add(t)

    def _add(self, t):
        for c in self.enc.row_clauses(t):
            self.S.add_clause(c)

    def solve(self, assumptions=(), timeout=None):
        """'sat' with a full-row-verified solution, 'unsat', or 'timeout'."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if deadline is None:
                res = self.S.solve(assumptions=list(assumptions))
            else:
                # PySAT's CaDiCaL cannot be interrupted: solve in conflict
                # chunks (learned clauses persist) and check the clock.
                while True:
                    if time.monotonic() >= deadline:
                        return "timeout", None
                    self.S.conf_budget(self.chunk)
                    res = self.S.solve_limited(assumptions=list(assumptions))
                    if res is not None:
                        break
            if res is False:
                return "unsat", None
            sol = self.enc.decode(self.S.get_model())
            bad = mismatches(self.win, sol, self.ins, self.want)
            if not bad:
                if self.win.allowed is not None:
                    from .resynth import splice
                    c = self.win.source
                    if c is None:
                        raise ValueError("ODC verification needs the source circuit")
                    new = splice(c, self.win, *sol)
                    if new.output_tables() != c.output_tables():
                        raise AssertionError("ODC model failed full 64-row splice verification")
                return "sat", sol
            for _ in range(8):
                if not bad:
                    break
                t = (bad & -bad).bit_length() - 1
                self._add(t)
                bad &= bad - 1

    def close(self):
        self.S.delete()


def solve_sequential(win, r, *, fence_list=None, timeout=None, **kw):
    """All fences in one process, one incremental solver. Returns (status,
    solution, per-fence records)."""
    if r == 0:
        raise ValueError("use resynth.synthesize for r = 0")
    fence_list = fence_list if fence_list is not None else fences(r, len(win.outputs))
    sess = Session(win, r, **kw)
    recs = []
    deadline = None if timeout is None else time.monotonic() + timeout
    status = "unsat"
    try:
        for fz in fence_list:
            t0, c0 = time.monotonic(), time.process_time()
            left = None if deadline is None else deadline - time.monotonic()
            # fz None: no cube, i.e. the monolithic encoding (still with the
            # lex / ignored-input symmetry breaking and CEGIS).
            st, sol = sess.solve(sess.enc.fence_assumptions(fz) if fz else [], left)
            recs.append(dict(fence=fz, status=st, wall=time.monotonic() - t0,
                             cpu=time.process_time() - c0))
            if st == "sat":
                return "sat", sol, recs
            if st == "timeout":
                status = "timeout"
                break
    finally:
        sess.close()
    return status, None, recs


# Parallel driver. Workers keep one Session per window (keyed by id) and
# pull single fences from a shared task stream.

_W: dict = {}
_SESS: dict = {}


def _work(task):
    key, fz, timeout, kw, cone_lb = task
    sess = _SESS.get(key)
    if sess is None:
        for k in list(_SESS):
            _SESS.pop(k).close()
        win, r = _W[key]
        sess = _SESS[key] = Session(win, r, **kw)
    t0, c0 = time.monotonic(), time.process_time()
    st, sol = sess.solve(sess.enc.fence_assumptions(fz, cone_lb), timeout)
    return dict(key=key, fence=fz, status=st, solution=sol, pid=os.getpid(),
                wall=time.monotonic() - t0, cpu=time.process_time() - c0,
                rows=len(sess.enc.rows))


@dataclass
class Result:
    status: str  # sat / unsat / timeout
    solution: tuple | None
    wall: float
    cpu: float
    fences: int
    records: list = field(default_factory=list)


def solve_parallel(win, r, *, jobs=None, fence_timeout=None, timeout=None,
                   fence_list=None, order="large-first", cone_lb=None, **kw) -> Result:
    """Fences solved independently by `jobs` processes. Stops at the first
    SAT (verified on all rows) or when every fence is UNSAT. A fence that
    hits fence_timeout, or the global timeout, makes the result 'timeout'."""
    jobs = jobs or os.cpu_count()
    fl = list(fence_list if fence_list is not None else fences(r, len(win.outputs)))
    if cone_lb is not None:
        fl = [fz for fz in fl if fence_ok(fz, cone_lb)]
    if order == "large-first":
        # Few, wide levels tend to be the hardest cubes; start them first.
        fl.sort(key=lambda fz: (len(fz), -max(fz)))
    key = (id(win), r, time.monotonic())
    _W.clear()
    _W[key] = (win, r)
    t0 = time.monotonic()
    recs, status, sol = [], "unsat", None
    ctx = mp.get_context("fork")
    pool = ctx.Pool(jobs)
    try:
        it = pool.imap_unordered(_work, [(key, fz, fence_timeout, kw, cone_lb) for fz in fl], chunksize=1)
        for _ in fl:
            left = None if timeout is None else timeout - (time.monotonic() - t0)
            if left is not None and left <= 0:
                status = "timeout"
                break
            try:
                rec = it.next(timeout=left)
            except mp.TimeoutError:
                status = "timeout"
                break
            s = rec.pop("solution")
            recs.append(rec)
            if rec["status"] == "sat":
                status, sol = "sat", s
                break
            if rec["status"] == "timeout":
                status = "timeout"
                if fence_timeout is not None and timeout is None:
                    continue
                break
    finally:
        pool.terminate()
        pool.join()
    wall = time.monotonic() - t0
    return Result(status, sol, wall, sum(r_["cpu"] for r_ in recs), len(fl), recs)
