# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Exact gate ordering to minimize peak simultaneously live registers.

Reorders a standalone S-box circuit's gates (without changing its function) to
minimize register pressure (`Circuit.peak_live()`). Used by `desboxes.resynth`
to score and emit low-register-pressure circuits after SAT window resynthesis,
and useful when targeting register-constrained standalone S-box or CPU/SIMD
implementations. Neither the CGP search core nor the full-DES GPU kernel builds
depend on it (`ptxas` schedules the full netlist independently).

Uses the same register model as Circuit.peak_live(): operands die at their
last reader, the destination may reuse a dying register, outputs are
accumulated eagerly, and fused outputs write straight into *out_k.

The search is iterative tightening of a bound B: a depth-first search over
executed-node sets (downsets of the DAG), memoizing sets from which no
completion stays within B. It is exact when it finishes within the budget.
"""

from __future__ import annotations

import time

from .circuit import NUM_INPUTS, Circuit


class _Budget(Exception):
    pass


def _prepare(c: Circuit, fuse: bool):
    c = c.compacted()
    n = len(c.nodes)
    fus = c.fusable_outputs() if fuse else [False] * 4
    fused = {c.outputs[k] for k in range(4) if fus[k]}
    ops = [c.effective_operands(NUM_INPUTS + i) for i in range(n)]
    preds = [0] * n
    cons = [0] * (NUM_INPUTS + n)  # value -> mask of gates reading it
    for i, refs in enumerate(ops):
        for r in refs:
            cons[r] |= 1 << i
        # Order must respect every operand slot, even ones the immediate
        # ignores, so the emitted code never names an undefined value.
        nd = c.nodes[i]
        for r in (nd.a, nd.b, nd.c):
            if r >= NUM_INPUTS:
                preds[i] |= 1 << (r - NUM_INPUTS)
    produces = [(NUM_INPUTS + i) not in fused for i in range(n)]
    return c, n, ops, preds, cons, produces


def _live_count(S: int, n: int, cons: list, produces: list) -> int:
    cnt = 0
    for v in range(NUM_INPUTS):
        if cons[v] & ~S:
            cnt += 1
    for i in range(n):
        if S >> i & 1 and produces[i] and cons[NUM_INPUTS + i] & ~S:
            cnt += 1
    return cnt


def min_peak_order(c: Circuit, fuse: bool = True, seconds: float = 30.0):
    """Return (circuit reordered for minimum peak, peak, exact?)."""
    c, n, ops, preds, cons, produces = _prepare(c, fuse)
    full = (1 << n) - 1
    deadline = time.monotonic() + seconds

    def step(S, i):
        S2 = S | 1 << i
        cnt = _live_count(S2, n, cons, produces)
        if produces[i] and not (cons[NUM_INPUTS + i] & ~S2):
            cnt += 1  # defined, accumulated, then freed
        return cnt, S2

    def feasible(B):
        fail = set()
        order = []
        calls = [0]

        def dfs(S):
            if S == full:
                return True
            if S in fail:
                return False
            calls[0] += 1
            if not calls[0] & 0x3FF and time.monotonic() > deadline:
                raise _Budget
            ready = []
            for i in range(n):
                if not S >> i & 1 and preds[i] & ~S == 0:
                    cnt, S2 = step(S, i)
                    if cnt <= B:
                        ready.append((cnt, i, S2))
            ready.sort()
            for _, i, S2 in ready:
                order.append(i)
                if dfs(S2):
                    return True
                order.pop()
            fail.add(S)
            return False

        if _live_count(0, n, cons, produces) > B:
            return None
        return order if dfs(0) else None

    best_order = list(range(n))
    best = c.peak_live(fuse=fuse)
    exact = True
    try:
        B = best - 1
        while B >= 0:
            o = feasible(B)
            if o is None:
                break
            best_order, best = o, B
            B -= 1
    except _Budget:
        exact = False

    # Rebuild the circuit in the new order.
    remap = {i: i for i in range(NUM_INPUTS)}
    out = Circuit()
    for i in best_order:
        node = c.nodes[i]
        remap[NUM_INPUTS + i] = out.add(remap[node.a], remap[node.b], remap[node.c], node.imm)
    out.outputs = [None if o is None else remap[o] for o in c.outputs]
    assert out.peak_live(fuse=fuse) == best
    return out, best, exact
