# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""3-input LUT (LOP3) technology mapping and gate elimination for a DES Netlist.

Acts as a lossless LOP3 compressor on the unrolled 16-round `Netlist` produced
by `desboxes.desnet.build()`. During search, the CGP core (`cgp/core.c`) does
not run `lutmap` on every proposal; instead it scores single S-boxes with a
fast local proxy (`ctx = 2 * gates - fused`) that rewards leaving a free
operand slot on output gates ("fusable outputs"). Once CGP finishes, `lutmap`
runs on the assembled 8-box netlist to convert that potential into actual LOP3
savings — folding fusable outputs into the round's `B[d] ^= x_k` accumulation
XORs, absorbing input key XORs into first-layer 2-input gates, and collapsing
any other <=3-input cones across S-box and round boundaries.

Two stages:
1. Cut-based 3-LUT mapping (`enumerate_cuts` -> `map_netlist` ->
   `mapped_netlist`): enumerates up to `max_cuts` 3-feasible priority cuts per
   node, picks cuts by area flow, and refines with exact local area
   (reference-counting, as in ABC's `if -a`), duplicating small gates where it
   reduces total LOP3s.
2. Greedy gate elimination (`eliminate`): absorbs any remaining gate whose
   consumers all stay within <=3 inputs after inlining, with optional knobs
   (`limit`, `max_span`, `max_consumers`) to trade LOP3 count against register
   pressure.
"""

from __future__ import annotations

from .desnet import Netlist


def _fanouts(net: Netlist) -> list:
    fo = [0] * (net.num_leaves + len(net.gates))
    for a, b, c, imm in net.gates:
        for x in {a, b, c}:
            fo[x] += 1
    for o in net.outputs:
        fo[o] += 1
    return fo


def _support(net: Netlist, n: int) -> tuple:
    """Fanins the gate's function actually depends on."""
    from .circuit import lop3_support

    a, b, c, imm = net.gates[n - net.num_leaves]
    return tuple(sorted({x for x, used in zip((a, b, c), lop3_support(imm)) if used}))


def enumerate_cuts(net: Netlist, max_cuts: int = 10, area_of=None, refs=None) -> list:
    """Priority cuts per node (leaves -> [(n,)])."""
    L = net.num_leaves
    N = L + len(net.gates)
    fo = refs if refs is not None else [max(f, 1) for f in _fanouts(net)]
    af = [0.0] * N  # area flow of the best cut
    cuts = [[(i,)] for i in range(L)] + [None] * len(net.gates)
    for n in range(L, N):
        sup = _support(net, n)
        cand = {(n,)} if False else set()
        partial = [()]
        for x in sup:
            nxt = set()
            for p in partial:
                for cx in cuts[x]:
                    m = tuple(sorted(set(p) | set(cx)))
                    if len(m) <= 3:
                        nxt.add(m)
            partial = nxt
        cand = partial
        scored = []
        for cut in cand:
            flow = 1.0 + sum(af[l] / max(fo[l], 1) for l in cut)
            scored.append((flow, len(cut), cut))
        scored.sort()
        keep = [s[2] for s in scored[:max_cuts]]
        af[n] = scored[0][0] if scored else 1.0
        cuts[n] = keep + [(n,)]
    return cuts


def _mffc_area(n, cut, best, refs, L, deref: bool) -> int:
    """Exact local area: LOP3s needed for n with `cut`, given current refs.
    deref=True removes the cone (decrementing refs) and returns its size;
    deref=False re-adds it."""
    area = 1
    for l in cut:
        if l < L:
            continue
        if deref:
            refs[l] -= 1
            if refs[l] == 0:
                area += _mffc_area(l, best[l], best, refs, L, True)
        else:
            if refs[l] == 0:
                area += _mffc_area(l, best[l], best, refs, L, False)
            refs[l] += 1
    return area


def map_netlist(net: Netlist, max_cuts: int = 10, rounds: int = 4) -> dict:
    """Return {node: cut} for the mapped (used) nodes."""
    L = net.num_leaves
    N = L + len(net.gates)
    cuts = enumerate_cuts(net, max_cuts)
    # Initial selection: first (best area-flow) cut.
    best = {n: cuts[n][0] for n in range(L, N)}

    def compute_refs():
        refs = [0] * N
        stack = [o for o in net.outputs if o >= L]
        for o in net.outputs:
            refs[o] += 1
        seen = set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            for l in best[n]:
                refs[l] += 1
                if l >= L:
                    stack.append(l)
        return refs

    for it in range(rounds):
        # Area-flow pass with refs from the current cover (except first time).
        if it > 0:
            refs = compute_refs()
            cuts = enumerate_cuts(net, max_cuts, refs=[max(r, 1) for r in refs])
            for n in range(L, N):
                best[n] = cuts[n][0]
        # Exact-area refinement in topological order.
        refs = compute_refs()
        for n in range(L, N):
            options = [c for c in cuts[n] if c != (n,)]
            if refs[n] > 0:
                _mffc_area(n, best[n], best, refs, L, True)
                bc, ba = None, None
                for c in options:
                    a = _mffc_area(n, c, best, refs, L, False)
                    _mffc_area(n, c, best, refs, L, True)
                    if ba is None or a < ba:
                        bc, ba = c, a
                best[n] = bc
                _mffc_area(n, bc, best, refs, L, False)
            else:
                best[n] = options[0]
    used = {}
    stack = [o for o in net.outputs if o >= L]
    while stack:
        n = stack.pop()
        if n in used:
            continue
        used[n] = best[n]
        stack.extend(l for l in best[n] if l >= L)
    return used


def cut_function(net: Netlist, n: int, cut: tuple) -> int:
    """LOP3 immediate of node n over cut leaves (padded to 3)."""
    L = net.num_leaves
    pats = (0xF0, 0xCC, 0xAA)
    val = {l: pats[i] for i, l in enumerate(cut)}
    from .circuit import lop3, lop3_support

    def ev(x):
        if x in val:
            return val[x]
        if x < L:
            raise ValueError(f"cut {cut} of {n} does not cover leaf {x}")
        a, b, c, imm = net.gates[x - L]
        ops = [a, b, c]
        sup = lop3_support(imm)
        v = lop3(*(ev(ops[i]) if sup[i] else 0 for i in range(3)), imm)
        val[x] = v
        return v

    return ev(n) & 0xFF


def mapped_netlist(net: Netlist, used: dict) -> Netlist:
    """Rebuild the mapped cover as a new Netlist (topological order)."""
    L = net.num_leaves
    out = Netlist()
    new = {i: i for i in range(L)}
    for n in sorted(used):
        cut = used[n]
        imm = cut_function(net, n, cut)
        leaves = [new[l] for l in cut] + [new[cut[0]]] * (3 - len(cut))
        new[n] = out.add(*leaves, imm, net.tag[n - L])
    out.outputs = [new[o] for o in net.outputs]
    return out


def _eff(gate) -> tuple:
    from .circuit import lop3_support

    a, b, c, imm = gate
    return tuple(sorted({x for x, u in zip((a, b, c), lop3_support(imm)) if u}))


def _compose(net: Netlist, consumer: int, victim: int) -> tuple:
    """Gate for `consumer` with `victim` inlined (support must stay <= 3)."""
    L = net.num_leaves
    sup = sorted((set(_eff(net.gates[consumer - L])) - {victim}) | set(_eff(net.gates[victim - L])))
    assert len(sup) <= 3
    tmp = Netlist(gates=net.gates, outputs=[], tag=net.tag)
    imm = cut_function(tmp, consumer, tuple(sup))
    leaves = list(sup) + [sup[0]] * (3 - len(sup))
    return (*leaves, imm)


def eliminate(net: Netlist, order: str = "topo", allow=None, max_span=None,
              limit=None, max_consumers=None, select=None) -> Netlist:
    """Greedily remove nodes all of whose consumers can absorb them (support of
    every consumer stays <= 3). Returns a compacted Netlist.

    allow: only eliminate gates whose tag is in this set (None = all).
    max_span: only eliminate if every consumer is at most this many gates
      later (a crude limit on how far the fanins' live ranges get extended).
    limit: stop after this many eliminations (trades LOP3s for registers).
    max_consumers: only eliminate gates with at most this many consumers.
    select: optional predicate(old gate index, consumers) -> bool."""
    L = net.num_leaves
    gates = list(net.gates)
    tags = list(net.tag)
    alive = [True] * len(gates)
    outs = set(net.outputs)
    cons = {}
    for i, g in enumerate(gates):
        for x in _eff(g):
            cons.setdefault(x, set()).add(L + i)
    work = Netlist(gates=gates, outputs=net.outputs, tag=tags)
    idx = range(len(gates)) if order == "topo" else range(len(gates) - 1, -1, -1)
    done = 0
    changed = True
    while changed and (limit is None or done < limit):
        changed = False
        for i in idx:
            n = L + i
            if not alive[i] or n in outs or (allow is not None and tags[i] not in allow):
                continue
            cs = list(cons.get(n, ()))
            if max_span is not None and any(c - n > max_span for c in cs):
                continue
            if max_consumers is not None and len(cs) > max_consumers:
                continue
            if select is not None and not select(i, cs):
                continue
            if limit is not None and done >= limit:
                break
            sn = set(_eff(gates[i]))
            if all(len((set(_eff(gates[c - L])) - {n}) | sn) <= 3 for c in cs):
                for c in cs:
                    old = set(_eff(gates[c - L]))
                    gates[c - L] = _compose(work, c, n)
                    for x in old - set(_eff(gates[c - L])):
                        cons[x].discard(c)
                    for x in _eff(gates[c - L]):
                        cons.setdefault(x, set()).add(c)
                for x in sn:
                    cons[x].discard(n)
                alive[i] = False
                cons.pop(n, None)
                done += 1
                changed = True
    out = Netlist()
    new = {i: i for i in range(L)}
    for i, g in enumerate(gates):
        if alive[i] and (L + i in outs or cons.get(L + i)):
            a, b, c, imm = g
            new[L + i] = out.add(new[a], new[b], new[c], imm, tags[i])
    out.outputs = [new[o] for o in net.outputs]
    return out
