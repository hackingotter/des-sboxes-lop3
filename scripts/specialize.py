# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Specialize the whole-iteration netlist for fixed key bits, then re-map and
re-eliminate -- to test whether resynthesis beats the compiler's constant
folding (the counter-sweep kernel).

A fixed key bit becomes a constant leaf. We constant-propagate through every
LOP3 (cofactor its 8-bit immediate), dropping gates that become constant and
turning identity/inverter gates into wire references with a polarity carried
in the consumer's immediate. The result is a Netlist over the same 120 leaf
ids (fixed key leaves left unused), which map_netlist + eliminate re-optimize.

  python scripts/specialize.py            # sweep over #fixed bits vs folding
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from desboxes import desnet, lutmap  # noqa: E402
from desboxes.circuit import lop3  # noqa: E402
from net_kernel import load_sets  # noqa: E402

PATS = (0xF0, 0xCC, 0xAA)


def specialize(net: desnet.Netlist, const: dict) -> desnet.Netlist:
    """const: {key leaf id -> 0 or 1}. Returns a constant-propagated Netlist."""
    L = net.num_leaves
    out = desnet.Netlist()
    # ref[node] = ('c', bit) | ('n', newid, pol)   (pol: output is inverted)
    ref = {}
    for i in range(L):
        ref[i] = ("c", const[i]) if i in const else ("n", i, 0)
    for gi, (a, b, c, imm) in enumerate(net.gates):
        slots = [ref[a], ref[b], ref[c]]
        # Distinct live variables feeding this gate.
        live = []  # (newid, pol, slot_mask_of_pattern)
        order = {}
        for si, r in enumerate(slots):
            if r[0] == "n":
                order.setdefault((r[1], r[2]), []).append(si)
        livevars = list(order)  # list of (newid, pol)
        # Build truth table of the gate output over assignments of livevars.
        n = len(livevars)
        table = []
        for m in range(1 << n):
            # Determine each slot's logical bit, form the row index, read imm.
            pat = 0
            for si, r in enumerate(slots):
                if r[0] == "c":
                    bit = r[1]
                else:
                    k = livevars.index((r[1], r[2]))
                    bit = ((m >> k) & 1) ^ r[2]  # undo stored polarity -> raw var; apply below
                    # r[2] is pol of the ref; raw var value = assignment bit; logical = bit? Careful.
                    bit = (m >> k) & 1  # assignment is the LOGICAL value of ref (var^pol)
                pat |= bit << (2 - si)
            table.append((imm >> pat) & 1)
        if all(v == table[0] for v in table):
            ref[L + gi] = ("c", table[0])
            continue
        if n == 1:
            # identity or inverter of the single live var
            (nid, pol0) = livevars[0]
            inv = table[0] == 1  # output == ~assignment when table[0]=1
            ref[L + gi] = ("n", nid, pol0 ^ (1 if inv else 0))
            continue
        # n == 2 or 3: emit a gate over the live vars (raw newids), imm folds
        # in each var's polarity.
        vids = [v[0] for v in livevars]
        pols = [v[1] for v in livevars]
        # Build 3-input imm by mapping new slots s0..s(n-1) -> raw vars; pad.
        new_imm = 0
        for p in range(8):
            bits = [(p >> (2 - s)) & 1 for s in range(3)]  # slot values s0,s1,s2
            # logical assignment for livevar k = bits[k] ^ pols[k]; look up table
            m = 0
            for k in range(n):
                if (bits[k] ^ pols[k]):
                    m |= 1 << k
            if table[m]:
                new_imm |= 1 << p
        leaves = list(vids) + [vids[0]] * (3 - n)
        tag = net.tag[gi]
        nid = out.add(leaves[0], leaves[1], leaves[2], new_imm, tag)
        ref[L + gi] = ("n", nid, 0)
    # Resolve outputs; materialize const/inverted outputs with a tiny gate.
    outs = []
    for o in net.outputs:
        r = ref[o]
        if r[0] == "c":
            outs.append(out.add(0, 0, 0, 0xFF if r[1] else 0x00, "acc"))
        elif r[2] == 0:
            outs.append(r[1])
        else:
            outs.append(out.add(r[1], r[1], r[1], 0x0F, "acc"))  # NOT a (0xF0->inv=0x0F)
    out.outputs = outs
    return out


def check_specialized(net, spec, const, seed=1, width=16):
    rng = random.Random(seed)
    mask = (1 << width) - 1
    full = 0xFFFFFFFFFFFFFFFF & mask
    leaves = []
    for i in range(net.num_leaves):
        if i in const:
            leaves.append(full if const[i] else 0)
        else:
            leaves.append(rng.getrandbits(width))
    sv = spec.simulate(leaves, mask)
    nv = net.simulate(leaves, mask)
    return [sv[o] for o in spec.outputs] == [nv[o] for o in net.outputs]


def mapped_count(net):
    return len(lutmap.eliminate(lutmap.mapped_netlist(net, lutmap.map_netlist(net))).gates)


def main():
    net = desnet.build(load_sets()["ours"], 0)
    base = mapped_count(net)
    print(f"baseline (no fixed bits): {base} LOP3")
    print(f"{'fixed':>5} {'LOP3':>6} {'saved':>6} {'per-bit':>7}")
    rng = random.Random(0)
    # Fix the highest key leaves first (like the sweep's constant bits).
    keyleaves = list(range(desnet.NB, desnet.NB + desnet.NK))
    for nfix in (4, 8, 16, 24, 32, 44, 56):
        const = {k: rng.randint(0, 1) for k in keyleaves[-nfix:]}
        spec = specialize(net, const)
        assert check_specialized(net, spec, const), f"specialize wrong at {nfix}"
        c = mapped_count(spec)
        print(f"{nfix:5} {c:6} {base - c:6} {(base - c) / nfix:7.2f}")


if __name__ == "__main__":
    main()
