# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Key-XOR-aware window resynthesis (used as part of SAT).

In a bitsliced DES round every S-box input is a_i = B_i ^ K_i, one LOP3
each (48 per round, ~19% of all LOP3s). If every gate that reads a_i depends
on at most one other wire w, each of them can be rewritten as
LOP3(B_i, K_i, w) and the XOR disappears. `Circuit.key_count()` counts S-box
ops + output accumulations + non-absorbed key XORs.

Known circuits absorb nothing: each input feeds 3-8 gates, nearly all
3-input. This search tries to create absorbable inputs: it picks a target
input t, and besides lowering key_count it walks plateaus that lower the
number of 3-input consumers of t (`wide_consumers`), with the SAT windows
constrained so that already-absorbed inputs stay absorbable.
"""

from __future__ import annotations

import random
import time

from .circuit import NUM_INPUTS, Circuit
from .resynth import make_window, normalize, random_window, splice, synthesize, _fanouts, _operands


def key_score(c: Circuit, target: int) -> tuple:
    A = c.absorbed_inputs()
    wide = 0 if target in A else c.wide_consumers(target)
    return (c.key_count(), wide, c.peak_live(), c.depth())


def _window_at(c: Circuit, start: int, rng, size: int, max_inputs: int, tt):
    fo = _fanouts(c)
    W = {start}
    while len(W) < size:
        fanin = sorted({r for n in W for r in _operands(c, n) if r >= NUM_INPUTS} - W)
        fanout = sorted({f for n in W for f in fo[n]} - W)
        pool = fanin if fanin and (not fanout or rng.random() < 0.6) else fanout
        if not pool:
            break
        W.add(rng.choice(pool))
    win = make_window(c, W, tt)
    if win is None or not 3 <= len(win.inputs) <= max_inputs:
        return None
    return win


def optimize_key(
    c: Circuit,
    sbox: int,
    seconds: float,
    rng: random.Random,
    max_window: int = 7,
    max_inputs: int = 9,
    conf_budget: int = 20000,
    uphill_prob: float = 0.05,
    retarget_after: int = 300,
    log=print,
) -> Circuit:
    cur = normalize(c)
    assert cur.verify(sbox)
    best = cur

    def pick_target(circ):
        A = circ.absorbed_inputs()
        free = [i for i in range(NUM_INPUTS) if i not in A]
        if not free:
            return 0
        w = {i: circ.wide_consumers(i) for i in free}
        lo = min(w.values())
        # Mostly the easiest input, sometimes any.
        pool = [i for i in free if w[i] == lo] if rng.random() < 0.7 else free
        return rng.choice(pool)

    t = pick_target(cur)
    stale = 0
    stats = {"windows": 0, "improve": 0, "plateau": 0, "uphill": 0, "retarget": 0}
    # frontier[#absorbed] = best circuit (by key_score) with that many absorbed inputs
    frontier = {}

    def note(circ):
        n = len(circ.absorbed_inputs())
        if n not in frontier or key_score(circ, 0)[0::2] < key_score(frontier[n], 0)[0::2]:
            frontier[n] = circ
    deadline = time.monotonic() + seconds
    log(f"  S{sbox + 1}: start key_count {cur.key_count()} target a{t + 1} "
        f"wide {cur.wide_consumers(t)}")
    while time.monotonic() < deadline:
        tt = cur.simulate()
        size = rng.randint(1, max_window)
        cons = [n for n in cur.input_consumers(t) if len(cur.effective_operands(n)) > 2]
        if cons and rng.random() < 0.7:
            win = _window_at(cur, rng.choice(cons), rng, size, max_inputs, tt)
        else:
            win = random_window(cur, rng, size, max_inputs, tt)
        if win is None:
            continue
        stats["windows"] += 1
        k = len(win.nodes)
        A = set(cur.absorbed_inputs())
        idx = {w: j for j, w in enumerate(win.inputs)}
        keep = {idx[i] for i in A if i in idx}
        push = keep | ({idx[t]} if t in idx else set())
        s_cur = key_score(cur, t)
        cands = []

        def consider(sol):
            c2 = splice(cur, win, *sol)
            if not c2.verify(sbox):
                raise RuntimeError("resynthesis produced an incorrect circuit")
            cands.append(c2)

        for r in range(k - 1, -1, -1):  # fewer gates
            sol = synthesize(win, r, conf_budget=conf_budget, absorb=keep)
            if not sol:
                break
            consider(sol)
        if t in idx:  # same / one more gate, but t's consumers in the window 2-input
            for r in (k, k + 1):
                sol = synthesize(win, r, conf_budget=conf_budget, rng=rng, absorb=push)
                if sol:
                    consider(sol)
                    break
        fus = cur.fusable_outputs()
        want = [o for o, g in enumerate(win.outputs)
                if win.fusion_ok[o] and not fus[win.circuit_outputs[g][0]]]
        if want:
            sol = synthesize(win, k, fuse={rng.choice(want)}, conf_budget=conf_budget, absorb=keep)
            if sol:
                consider(sol)
        if not cands and rng.random() < 0.3:  # plateau
            sol = synthesize(win, k, conf_budget=conf_budget, rng=rng, absorb=keep)
            if sol:
                consider(sol)
        if not cands:
            stale += 1
        else:
            new = min(cands, key=lambda x: key_score(x, t))
            s_new = key_score(new, t)
            if s_new[:2] < s_cur[:2]:
                stats["improve"] += 1
                cur, stale = new, 0
            elif s_new[:2] == s_cur[:2]:
                stats["plateau"] += 1
                cur, stale = new, stale + 1
            elif (s_new[0] == s_cur[0] + 1 and s_new[1] < s_cur[1]
                  and rng.random() < uphill_prob):
                stats["uphill"] += 1
                cur, stale = new, stale + 1
            else:
                stale += 1
        note(cur)
        if key_score(cur, t)[0] < key_score(best, t)[0] or (
            key_score(cur, t)[0] == key_score(best, t)[0]
            and key_score(cur, t)[2:] < key_score(best, t)[2:]
        ):
            best = cur
            log(f"  S{sbox + 1}: key_count {best.key_count()} (acc {best.acc_count()}, "
                f"absorbed {[f'a{i + 1}' for i in best.absorbed_inputs()]}, "
                f"peak {best.peak_live()}, depth {best.depth()})")
        if t in cur.absorbed_inputs() or stale >= retarget_after:
            stats["retarget"] += 1
            if stale >= retarget_after:
                cur = best if rng.random() < 0.5 else cur
            t = pick_target(cur)
            stale = 0
    log(f"  S{sbox + 1}: done {stats}")
    log(f"  S{sbox + 1}: frontier " + ", ".join(
        f"{n} absorbed: acc {f.acc_count()} key {f.key_count()}" for n, f in sorted(frontier.items())))
    optimize_key.frontier = frontier
    assert best.verify(sbox)
    return best


# ---------------------------------------------------------------------------
# Physical form: inputs B1..B6, K1..K6 (12 wires), verified over 4096 rows
# ---------------------------------------------------------------------------


def physical(c: Circuit) -> tuple:
    """Lower c to explicit gates over 12 wires: ids 0..5 = B1..B6, 6..11 =
    K1..K6. Non-absorbed inputs get an XOR gate; each consumer of an absorbed
    input i becomes LOP3(B_i, K_i, w). Returns (gates, outputs) with
    gates[g] = (x, y, z, imm) on ids 12+g."""
    c = c.compacted()
    A = set(c.absorbed_inputs())
    gates, wid = [], {}

    def add(x, y, z, imm):
        gates.append((x, y, z, imm & 0xFF))
        return 12 + len(gates) - 1

    for i in range(NUM_INPUTS):
        if i not in A:
            wid[i] = add(i, 6 + i, 6 + i, 0x3C)  # B ^ K
    for n in range(NUM_INPUTS, c.size):
        node = c.nodes[n - NUM_INPUTS]
        ops = c.effective_operands(n)
        hit = [r for r in ops if r in A]
        if not hit:
            wid[n] = add(wid[node.a], wid[node.b], wid[node.c], node.imm)
            continue
        i = hit[0]
        w = next((r for r in ops if r != i), i)
        # new(Bi, Ki, w) = old(..., a_i = Bi ^ Ki, ..., w, ...)
        imm = 0
        for row in range(8):
            bi, ki, wv = row >> 2 & 1, row >> 1 & 1, row & 1
            val = {i: bi ^ ki, w: wv} if w != i else {i: bi ^ ki}
            fa, fb, fc = (val.get(r, 0) for r in (node.a, node.b, node.c))
            imm |= (node.imm >> (fa << 2 | fb << 1 | fc) & 1) << row
        wid[n] = add(i, 6 + i, wid[w] if w != i else 6 + i, imm)
    return gates, [wid[o] for o in c.outputs]


def verify_physical(c: Circuit, sbox: int) -> bool:
    """Exhaustively check the 12-input physical form against S(B ^ K), also
    checking that it has key_count() - 4 + fusable gates."""
    from .sboxes import sbox_lookup

    full = (1 << 4096) - 1

    def lop3(a, b, c_, imm):
        out = 0
        na, nb, nc = ~a & full, ~b & full, ~c_ & full
        for i in range(8):
            if imm >> i & 1:
                out |= (a if i & 4 else na) & (b if i & 2 else nb) & (c_ if i & 1 else nc)
        return out

    gates, outs = physical(c)
    if len(gates) != c.key_count() - 4 + sum(c.fusable_outputs()):
        return False
    rows = 1 << 12
    # wire v (0..11): bit r of its table = bit (11 - v) of row index r
    tt = [sum(1 << r for r in range(rows) if r >> (11 - v) & 1) for v in range(12)]
    for x, y, z, imm in gates:
        tt.append(lop3(tt[x], tt[y], tt[z], imm))
    for r in range(rows):
        b, k = r >> 6, r & 63
        s = sbox_lookup(sbox, b ^ k)
        for o in range(4):
            if (tt[outs[o]] >> r & 1) != (s >> (3 - o) & 1):
                return False
    return True
