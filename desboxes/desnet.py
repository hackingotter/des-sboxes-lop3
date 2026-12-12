# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT
#
# The underlying DES tables and mathematical formulas are NOT copyrighted.

"""Whole-kernel netlist of one bitsliced DES iteration (16 unrolled DES rounds).

Models a fully unrolled 16-round bitsliced DES loop body:
64 state vectors B (B[0..31] = L, B[32..63] = R after IP), 56 key vectors K,
16 rounds alternating which half feeds the S-boxes and which half is
XOR-accumulated, each S-box input being B[E] ^ K[round key bit]. The final
half swap is a free relabeling and is not part of the netlist.

Also provides:
- End-to-end verification (`reference`, `check`): simulates the whole 16-round
  LOP3 netlist on bitsliced inputs/keys and verifies all 64 output bits against
  a direct table-lookup DES reference implementation.
- Downstream input for whole-iteration optimization and codegen: the resulting
  `Netlist` feeds `desboxes.lutmap` (in-context LOP3 counting and mapping) as
  well as the CUDA/PTX kernel builders and single-DES sweep/patching scripts.

Every node is a LOP3 (3 fanins + 8-bit immediate, imm = f(0xF0, 0xCC, 0xAA)).
Node ids: 0..63 are the B leaves, 64..119 the K leaves, then gates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .circuit import NUM_INPUTS, Circuit, lop3

# fmt: off
E = [32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 14, 15, 16, 17,
     16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25, 24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1]
P = [16, 7, 20, 21, 29, 12, 28, 17, 1, 15, 23, 26, 5, 18, 31, 10,
     2, 8, 24, 14, 32, 27, 3, 9, 19, 13, 30, 6, 22, 11, 4, 25]
PC2 = [14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10, 23, 19, 12, 4, 26, 8, 16, 7, 27, 20, 13, 2,
       41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48, 44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32]
SHIFTS = [1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1]
# fmt: on

NB, NK = 64, 56
XOR2 = 0xF0 ^ 0xCC
# f-function bit (S-box s output k -> 4s+k) lands on half-block bit P_INV[.]
P_INV = {P[i] - 1: i for i in range(32)}


def round_key_index(rnd: int, j: int) -> int:
    """Key vector (0..55, PC1 output order) used for round key bit j (0..47)."""
    sh = sum(SHIFTS[: rnd + 1])
    p = PC2[j] - 1
    if p < 28:
        return (p + sh) % 28
    return 28 + (p - 28 + sh) % 28


def salted_e(salt: int) -> list:
    """crypt(3) salt: bit i swaps E entries i and i+24 (12 salt bits)."""
    e = list(E)
    for i in range(12):
        if salt >> i & 1:
            e[i], e[i + 24] = e[i + 24], e[i]
    return e


@dataclass
class Netlist:
    gates: list = field(default_factory=list)  # (a, b, c, imm)
    outputs: list = field(default_factory=list)  # 64 node ids, final B
    tag: list = field(default_factory=list)  # per gate: 'key', 'acc', 'sbox'

    @property
    def num_leaves(self) -> int:
        return NB + NK

    def add(self, a, b, c, imm, tag) -> int:
        self.gates.append((a, b, c, imm))
        self.tag.append(tag)
        return self.num_leaves + len(self.gates) - 1

    def simulate(self, leaves: list, mask: int) -> list:
        v = list(leaves)
        for a, b, c, imm in self.gates:
            v.append(lop3(v[a], v[b], v[c], imm) & mask)
        return v


def build(circuits: list, salt: int = 0, rounds: int = 16) -> Netlist:
    """circuits: 8 Circuits (S1..S8), outputs[k] = DES output bit k (MSB first)."""
    e = salted_e(salt)
    net = Netlist()
    B = list(range(NB))
    for rnd in range(rounds):
        src, dst = (32, 0) if rnd % 2 == 0 else (0, 32)
        for s, c in enumerate(circuits):
            ins = []
            for j in range(6):
                bit = B[src + e[s * 6 + j] - 1]
                key = NB + round_key_index(rnd, s * 6 + j)
                ins.append(net.add(bit, key, key, XOR2, "key"))
            ids = ins + [None] * len(c.nodes)
            for i, g in enumerate(c.nodes):
                ids[NUM_INPUTS + i] = net.add(ids[g.a], ids[g.b], ids[g.c], g.imm, "sbox")
            for k in range(4):
                d = dst + P_INV[s * 4 + k]
                B[d] = net.add(B[d], ids[c.outputs[k]], ids[c.outputs[k]], XOR2, "acc")
    net.outputs = B
    return net


def reference(bits: list, keys: list, salt: int = 0, rounds: int = 16) -> list:
    """Direct (table-lookup) evaluation of the same data flow, for checking.
    bits/keys: lists of ints (bitsliced words)."""
    from .sboxes import sbox_lookup

    e = salted_e(salt)
    B = list(bits)
    width = max(max(bits + keys).bit_length(), 1)
    for rnd in range(rounds):
        src, dst = (32, 0) if rnd % 2 == 0 else (0, 32)
        newB = list(B)
        for s in range(8):
            ins = [B[src + e[s * 6 + j] - 1] ^ keys[round_key_index(rnd, s * 6 + j)]
                   for j in range(6)]
            outs = [0, 0, 0, 0]
            for lane in range(width):
                x = 0
                for j in range(6):
                    x = x << 1 | (ins[j] >> lane & 1)
                y = sbox_lookup(s, x)
                for k in range(4):
                    outs[k] |= (y >> (3 - k) & 1) << lane
            for k in range(4):
                d = dst + P_INV[s * 4 + k]
                newB[d] ^= outs[k]
        B = newB
    return B


def check(net: Netlist, salt: int = 0, rounds: int = 16, seed: int = 1, width: int = 64) -> bool:
    import random

    rng = random.Random(seed)
    mask = (1 << width) - 1
    bits = [rng.getrandbits(width) for _ in range(NB)]
    keys = [rng.getrandbits(width) for _ in range(NK)]
    v = net.simulate(bits + keys, mask)
    return [v[o] for o in net.outputs] == reference(bits, keys, salt, rounds)


def as_circuits(circuits) -> list:
    return [c if isinstance(c, Circuit) else Circuit.from_dict(c) for c in circuits]
