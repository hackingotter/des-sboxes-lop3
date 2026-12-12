# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Cross-boundary whole-netlist windows and counterexample-guided SAT synthesis.

Used as part of SAT resynthesis when windows span multiple S-boxes, key XORs,
or round boundaries on a `desnet.Netlist` (up to 14 inputs / 2^14 rows, too
wide to encode all truth-table rows into CNF at once). `cegis()` solves on a
small subset of rows, checks every candidate against ALL care rows using
Python's arbitrary-width integer ops (`lut`, `mismatches`), and adds failing
counterexamples until the replacement is exact or UNSAT. UNSAT on a subset
implies UNSAT on the full window; UNKNOWN proves nothing.
"""
from dataclasses import replace
from functools import lru_cache
import time

from .circuit import lop3_support, flip_operand
from .desnet import Netlist
from .resynth import Window, synthesize


def lut(a, b, c, imm, mask):
    # Shannon evaluation; unlike circuit.lop3 this supports >64 truth rows.
    lo = ((b & ((c if imm & 8 else 0) | (~c & mask if imm & 4 else 0))) |
          (~b & ((c if imm & 2 else 0) | (~c & mask if imm & 1 else 0))))
    hi = ((b & ((c if imm & 128 else 0) | (~c & mask if imm & 64 else 0))) |
          (~b & ((c if imm & 32 else 0) | (~c & mask if imm & 16 else 0))))
    return ((a & hi) | (~a & lo)) & mask


@lru_cache(maxsize=32)
def patterns(m):
    n = 1 << m
    mask = (1 << n) - 1
    # Geometric series of alternating runs, constructed with native bigints.
    return tuple(mask // ((1 << (1 << j)) + 1) << (1 << j) for j in range(m))


def packed(rows, width):
    # Assemble bytes before converting: no growing-bigint OR for every row.
    return tuple(int.from_bytes(bytes(
        sum(rows[t][j] << (t-start) for t in range(start, min(start+8, len(rows))))
        for start in range(0, len(rows), 8)), 'little') for j in range(width))


def mismatches(win, sol, ins=None, want=None):
    n = len(win.rows_in)
    mask = (1 << n) - 1
    v = list(ins if ins is not None else packed(win.rows_in, len(win.inputs)))
    want = want if want is not None else packed(win.rows_out, len(win.outputs))
    gates, outmap = sol
    for js, imm in gates:
        v.append(lut(*(v[j] for j in js), imm, mask))
    if win.allowed is not None:
        cols = [v[j] ^ (mask if pol else 0) for j, pol in outmap]
        return sum(1 << t for t in range(n)
                   if not (win.allowed[t] >> sum(((col >> t) & 1) << o
                                                 for o, col in enumerate(cols))) & 1)
    bad = 0
    for col, (j, pol) in zip(want, outmap):
        bad |= col ^ v[j] ^ (mask if pol else 0)
    return bad


def cegis(win, r, *, initial=8, rounds=64, telemetry=None, **kwargs):
    n = len(win.rows_in)
    selected = set(range(0, n, max(1, n // initial)))
    ins = packed(win.rows_in, len(win.inputs))
    want = packed(win.rows_out, len(win.outputs))
    history = []
    started = time.monotonic()
    for _ in range(rounds):
        ids = sorted(selected)
        sub = replace(win, rows_in=[win.rows_in[i] for i in ids],
                      rows_out=[win.rows_out[i] for i in ids])
        info = {}
        sol = synthesize(sub, r, compact=True, telemetry=info, **kwargs)
        history.append(info)
        if sol is None or sol is False:
            break
        bad = mismatches(win, sol, ins, want)
        if not bad:
            break
        # At most 8 fresh counterexamples, spread across the truth table.
        for _ in range(8):
            if not bad:
                break
            t = (bad & -bad).bit_length() - 1
            selected.add(t)
            bad &= bad - 1
    else:
        sol = None
    if telemetry is not None:
        telemetry.update(iterations=history, seconds=time.monotonic()-started,
                         full_rows=n, selected_rows=len(selected))
    return sol


def effective(g):
    return tuple(sorted({v for v, used in zip(g[:3], lop3_support(g[3])) if used}))


def net_window(net, nodes, max_inputs=14):
    W = set(nodes)
    L = net.num_leaves
    inputs = sorted({p for n in W for p in effective(net.gates[n-L])} - W)
    if not 3 <= len(inputs) <= max_inputs:
        return None
    seen, stack = set(), list(inputs)
    while stack:
        n = stack.pop()
        if n in W:
            return None
        if n < L or n in seen:
            continue
        seen.add(n)
        stack.extend(effective(net.gates[n-L]))
    outside = set(net.outputs)
    for i, g in enumerate(net.gates):
        if L+i not in W:
            outside.update(effective(g))
    outputs = sorted(W & outside)
    m = len(inputs)
    pats = patterns(m)
    mask = (1 << (1 << m)) - 1
    v = dict(zip(inputs, pats))
    for n in sorted(W):
        g = net.gates[n-L]
        v[n] = lut(*(v[p] if used else 0 for p, used in zip(g[:3], lop3_support(g[3]))), g[3], mask)
    ri = [tuple((t >> j) & 1 for j in range(m)) for t in range(1 << m)]
    ro = [tuple((v[o] >> t) & 1 for o in outputs) for t in range(1 << m)]
    return Window(sorted(W), inputs, outputs, ri, ro,
                  [o not in net.outputs for o in outputs], {}, [False]*len(outputs))


def net_splice(net, win, sol):
    gates, outmap = sol
    W = set(win.nodes)
    local = [('old', i) for i in win.inputs] + [('new', i) for i in range(len(gates))]
    repl = {o: (local[j], pol) for o, (j, pol) in zip(win.outputs, outmap)}
    items = {}
    for i, (js, imm) in enumerate(gates):
        items['new', i] = ([local[j] for j in js], imm, 'resynth')
    for i, g in enumerate(net.gates):
        n = net.num_leaves+i
        if n in W:
            continue
        refs, imm = [], g[3]
        for s, p in enumerate(g[:3]):
            if not lop3_support(g[3])[s]:
                p = effective(g)[0] if effective(g) else 0
            key, pol = repl.get(p, (('old', p), 0))
            if pol:
                imm = flip_operand(imm, s)
            refs.append(key)
        items['old', n] = (refs, imm, net.tag[i])
    out = Netlist()
    ids = {('old', i): i for i in range(net.num_leaves)}
    # Preserve the original schedule outside the window. Breadth-level
    # rebuilding inflates live ranges throughout all sixteen rounds, masking
    # useful equal-count boundary candidates with an unrelated register cost.
    visiting = set()
    def emit(k):
        if k in ids:
            return ids[k]
        if k in visiting:
            raise ValueError('cyclic replacement')
        visiting.add(k)
        refs, imm, tag = items[k]
        args = [emit(p) for p in refs]
        ids[k] = out.add(*args, imm, tag)
        visiting.remove(k)
        return ids[k]
    for k in items:
        if k[0] == 'old':
            emit(k)
    for o in net.outputs:
        k, pol = repl.get(o, (('old', o), 0))
        assert not pol
        out.outputs.append(emit(k))
    return out
