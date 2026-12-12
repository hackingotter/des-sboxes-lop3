# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Exact joint observability don't-care (ODC) relations for SAT window resynthesis.

Used by `desboxes.resynth` (`make_window(..., odc=True)`) and
`desboxes.topo_exact` to relax a subcircuit window's specification: instead of
forcing a replacement window to match the original window's output bits
verbatim, `output_relation()` finds every window output vector that still
produces the exact same final DES S-box outputs once propagated through the
surrounding circuit, and `relation_clauses()` encodes that allowed set as CNF
clauses for the SAT solver.

Implementation: enumerate all 2^q boundary vectors in parallel with Python
bitsets; re-evaluate outside gates (never freezing them to original values when
window-dependent); and intersect across all primary DES rows sharing a window
input pattern so the replacement depends only on the window's own inputs.
"""
from .circuit import NUM_INPUTS
from .large_search import lut, patterns


def vectors(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


def output_relation(c, win, tt=None):
    tt = c.simulate() if tt is None else tt
    q = len(win.outputs)
    mask = (1 << (1 << q)) - 1
    boundary = dict(zip(win.outputs, patterns(q)))
    W = set(win.nodes)
    rows = {row: mask for row in win.rows_in}
    for t in range(64):
        vals = [mask if (tt[i] >> t) & 1 else 0 for i in range(NUM_INPUTS)]
        for i, n in enumerate(c.nodes, NUM_INPUTS):
            if i in boundary:
                vals.append(boundary[i])
            elif i in W:
                vals.append(0)  # no outside consumer by definition of boundary
            else:
                vals.append(lut(vals[n.a], vals[n.b], vals[n.c], n.imm, mask))
        ok = mask
        for o in c.outputs:
            if o is not None:
                ok &= vals[o] if (tt[o] >> t) & 1 else mask ^ vals[o]
        key = tuple((tt[i] >> t) & 1 for i in win.inputs)
        rows[key] &= ok
    allowed = [rows[key] for key in win.rows_in]
    assert all((bits >> sum(b << o for o, b in enumerate(ro))) & 1
               for bits, ro in zip(allowed, win.rows_out))
    return allowed


def freedom(win):
    """Counts after intersection; a free cell can individually change in some
    allowed joint vector, not necessarily alongside other free cells."""
    q = len(win.outputs)
    cells = 0
    touched = set()
    for bits in win.allowed:
        vs = list(vectors(bits))
        varying = 0
        for v in vs[1:]:
            varying |= v ^ vs[0]
        cells += varying.bit_count()
        touched.update(o for o in range(q) if (varying >> o) & 1)
    return dict(care_rows=len(win.rows_in), output_cells=len(win.rows_in)*q,
                free_rows=sum(b.bit_count() > 1 for b in win.allowed),
                free_cells=cells, free_outputs=len(touched), outputs=q,
                allowed_vectors=sum(b.bit_count() for b in win.allowed),
                max_vectors=max(b.bit_count() for b in win.allowed))


def relation_clauses(bits, y, new):
    """Reduced ordered decision DAG, with forward implications from its root.

    Full subcubes collapse to True. Equal children share a node (and eliminate
    the decision). Only implications are needed: the asserted root forces the
    unique y-selected path to an accepting terminal. This is usually much
    smaller than either enumerating allowed-vector witnesses or forbidding
    every disallowed vector, especially with many unobservable outputs.
    """
    cache, cls = {}, []

    def build(values, depth):
        if not values:
            return False
        if len(values) == 1 << (len(y)-depth):
            return True
        key = depth, values
        if key in cache:
            return cache[key]
        lo = build(tuple(v >> 1 for v in values if not v & 1), depth+1)
        hi = build(tuple(v >> 1 for v in values if v & 1), depth+1)
        if type(lo) is type(hi) and lo == hi:
            return lo
        node = new()
        for branch, child in ((y[depth], lo), (-y[depth], hi)):
            if child is True:
                continue
            clause = [-node, branch]
            if child is not False:
                clause.append(child)
            cls.append(clause)
        cache[key] = node
        return node

    root = build(tuple(vectors(bits)), 0)
    if root is False:
        cls.append([])
    elif root is not True:
        cls.append([root])
    return cls
