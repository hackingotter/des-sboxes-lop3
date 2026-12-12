# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Straight-line LOP3 circuits: representation, bitslice simulation,
exhaustive verification, and the Turing cost model.

A circuit is a list of nodes in program order. Nodes 0..5 are the S-box
inputs b1..b6; every later node is a LOP3(a, b, c, imm) referencing earlier
nodes. Truth tables are 64-bit ints (see sboxes.py for the row convention),
so simulating a circuit over all 64 input combinations is one pass of
bitwise ops -- the same trick bitslice DES uses.

LOP3 immediate follows NVIDIA's convention: imm = f(0xF0, 0xCC, 0xAA), where
0xF0/0xCC/0xAA are the truth tables of a, b, c. Bit i of imm is f evaluated
at a = bit 2 of i, b = bit 1 of i, c = bit 0 of i.

Cost model (lexicographic, smaller is better):
  1. LOP3 count among nodes live from the outputs (dead code is free).
  2. Peak simultaneously-live values under the circuit's program order.
  3. Dependency depth in LOP3s (critical path; lower = more ILP).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .sboxes import FULL, INPUT_VAR_MASKS, target_columns

NUM_INPUTS = 6

# Common 2-input operations expressed as LOP3 immediates on (a, b, _).
A, B, C = 0xF0, 0xCC, 0xAA
IMM_AND = A & B
IMM_OR = A | B
IMM_XOR = A ^ B
IMM_ANDN = A & ~B & 0xFF  # a & ~b
IMM_MUX = (A & B) | (~A & C) & 0xFF  # a ? b : c  (== 0xCA)


def lop3_support(imm: int) -> tuple:
    """Which operand positions (a, b, c) the function `imm` actually depends on."""
    imm &= 0xFF
    dep_a = ((imm >> 4) & 0x0F) != (imm & 0x0F)
    dep_b = ((imm >> 2) & 0x33) != (imm & 0x33)
    dep_c = ((imm >> 1) & 0x55) != (imm & 0x55)
    return dep_a, dep_b, dep_c


def flip_operand(imm: int, pos: int) -> int:
    """Immediate computing f with operand `pos` (0=a, 1=b, 2=c) complemented."""
    m = 4 >> pos
    return sum(((imm >> (i ^ m)) & 1) << i for i in range(8))


def lop3(a: int, b: int, c: int, imm: int) -> int:
    """Evaluate LOP3 on 64-bit truth tables (bitwise over all rows)."""
    out = 0
    na, nb, nc = ~a & FULL, ~b & FULL, ~c & FULL
    for i in range(8):
        if (imm >> i) & 1:
            out |= (a if i & 4 else na) & (b if i & 2 else nb) & (c if i & 1 else nc)
    return out


@dataclass(frozen=True)
class LOP3:
    a: int
    b: int
    c: int
    imm: int


Node = LOP3  # alias; inputs are implicit indices 0..5


@dataclass
class Circuit:
    """A straight-line LOP3 program. `outputs[k]` is the node computing output
    bit k, or None if that output is not (yet) implemented."""

    nodes: list = field(default_factory=list)  # LOP3s; node id = 6 + index
    outputs: list = field(default_factory=lambda: [None] * 4)

    # ---- construction -------------------------------------------------
    def add(self, a: int, b: int, c: int, imm: int) -> int:
        n = NUM_INPUTS + len(self.nodes)
        for ref in (a, b, c):
            if not 0 <= ref < n:
                raise ValueError(f"node {n} references undefined node {ref}")
        self.nodes.append(LOP3(a, b, c, imm & 0xFF))
        return n

    @property
    def size(self) -> int:
        return NUM_INPUTS + len(self.nodes)

    # ---- simulation ---------------------------------------------------
    def simulate(self) -> list:
        """Truth table of every node (inputs first)."""
        tt = list(INPUT_VAR_MASKS)
        for n in self.nodes:
            tt.append(lop3(tt[n.a], tt[n.b], tt[n.c], n.imm))
        return tt

    def output_tables(self) -> list:
        tt = self.simulate()
        return [None if o is None else tt[o] for o in self.outputs]

    def verify(self, sbox: int, output_perm=(0, 1, 2, 3)) -> bool:
        """Exhaustively check all 64 rows against S-box `sbox` (0-based).
        `output_perm[k]` names which target column circuit output k computes,
        to absorb differing output-bit conventions."""
        targets = target_columns(sbox)
        got = self.output_tables()
        return all(
            got[k] is not None and got[k] == targets[output_perm[k]] for k in range(4)
        )

    # ---- cost model ---------------------------------------------------
    def live_nodes(self) -> set:
        """LOP3 node ids reachable from the outputs."""
        live, stack = set(), [o for o in self.outputs if o is not None]
        while stack:
            n = stack.pop()
            if n < NUM_INPUTS or n in live:
                continue
            live.add(n)
            node = self.nodes[n - NUM_INPUTS]
            stack.extend((node.a, node.b, node.c))
        return live

    def lut_count(self) -> int:
        return len(self.live_nodes())

    def depth(self) -> int:
        d = [0] * self.size
        for i, n in enumerate(self.nodes):
            d[NUM_INPUTS + i] = 1 + max(d[n.a], d[n.b], d[n.c])
        outs = [o for o in self.outputs if o is not None]
        return max((d[o] for o in outs), default=0)

    def peak_live(self, order=None, fuse: bool = True) -> int:
        """Peak number of simultaneously live values (registers) when the live
        nodes execute in `order` (default: program order).

        Model: inputs are live from the start until their last use. A node's
        operands (only those its immediate really depends on) are freed before
        its result is defined, so the destination may reuse a dying register.
        Each output is accumulated (`out_k ^= x_k`) right after x_k is
        defined, so x_k stays live only while later gates still read it. With
        `fuse`, a fusable output's node writes straight into `*out_k` and
        occupies no register. The four `*out_k` accumulators are not counted.
        """
        live = self.live_nodes()
        if order is None:
            order = [n for n in range(NUM_INPUTS, self.size) if n in live]
        fus = self.fusable_outputs() if fuse else [False] * 4
        fused = {self.outputs[k] for k in range(4) if fus[k]}
        rem = {}
        for n in order:
            for ref in self.effective_operands(n):
                rem[ref] = rem.get(ref, 0) + 1
        current = {i for i in range(NUM_INPUTS) if rem.get(i)}
        peak = len(current)
        for n in order:
            for ref in self.effective_operands(n):
                rem[ref] -= 1
                if not rem[ref]:
                    current.discard(ref)
            if n in fused:
                peak = max(peak, len(current))
                continue
            current.add(n)
            peak = max(peak, len(current))
            if not rem.get(n):
                current.discard(n)
        return peak

    def cost(self) -> tuple:
        """Lexicographic cost: (LUT count, peak live registers, depth)."""
        return (self.lut_count(), self.peak_live(fuse=False), self.depth())

    # ---- accumulated cost (what the GPU actually executes) -------------
    def effective_operands(self, n: int) -> list:
        """Distinct node ids LOP3 node `n` really depends on."""
        node = self.nodes[n - NUM_INPUTS]
        dep = lop3_support(node.imm)
        out = []
        for ref, d in zip((node.a, node.b, node.c), dep):
            if d and ref not in out:
                out.append(ref)
        return out

    def fusable_outputs(self) -> list:
        """For each output k: True if `out_k ^= x_k` can be done with a single
        LOP3(out_k, u, v), deleting x_k's own node. Requires x_k's node to
        depend on at most 2 distinct wires and to have no other use (no live
        LOP3 reads it and no other output is the same node)."""
        live = self.live_nodes()
        used = set()
        for n in live:
            node = self.nodes[n - NUM_INPUTS]
            used.update((node.a, node.b, node.c))
        res = []
        for k, o in enumerate(self.outputs):
            ok = (
                o is not None
                and o >= NUM_INPUTS
                and o not in used
                and self.outputs.count(o) == 1
                and len(self.effective_operands(o)) <= 2
            )
            res.append(ok)
        return res

    def acc_count(self) -> int:
        """Operations including the 4 output accumulations `out_k ^= x_k`:
        LUTs + 4 - (number of fusable outputs)."""
        return self.lut_count() + 4 - sum(self.fusable_outputs())

    def acc_cost(self) -> tuple:
        """Lexicographic cost under the accumulated model."""
        return (self.acc_count(), self.peak_live(), self.depth())

    # ---- key-XOR-aware cost ---------------------------------------------
    # In the DES round each S-box input is a_i = B_i ^ K_i (one LOP3). If every
    # gate reading a_i depends on at most one other wire w, it can read B_i and
    # K_i directly as LOP3(B_i, K_i, w) and the key XOR disappears.
    def input_consumers(self, i: int) -> list:
        """Live gates whose function really depends on input i."""
        return [n for n in sorted(self.live_nodes()) if i in self.effective_operands(n)]

    def wide_consumers(self, i: int) -> int:
        """How many consumers of input i block absorbing its key XOR (they
        depend on 3 wires)."""
        return sum(len(self.effective_operands(n)) > 2 for n in self.input_consumers(i))

    def absorbed_inputs(self) -> tuple:
        """Largest set A of inputs whose key XOR can be absorbed: every
        consumer of an input in A depends on <= 2 wires, and no gate reads two
        inputs of A (that would need 4 physical operands)."""
        cand = [i for i in range(NUM_INPUTS)
                if self.input_consumers(i) and self.wide_consumers(i) == 0]
        best = ()
        for mask in range(1 << len(cand)):
            A = tuple(cand[j] for j in range(len(cand)) if mask >> j & 1)
            if len(A) <= len(best):
                continue
            if all(sum(r in A for r in self.effective_operands(n)) <= 1
                   for n in self.live_nodes()):
                best = A
        return best

    def key_count(self) -> int:
        """Operations including the output accumulations and the 6 key XORs,
        minus the key XORs absorbed into first-layer gates."""
        return self.acc_count() + NUM_INPUTS - len(self.absorbed_inputs())

    # ---- utilities ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "nodes": [[n.a, n.b, n.c, n.imm] for n in self.nodes],
            "outputs": list(self.outputs),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Circuit":
        c = cls()
        for a, b, cc, imm in d["nodes"]:
            c.add(a, b, cc, imm)
        c.outputs = list(d["outputs"])
        return c

    def compacted(self) -> "Circuit":
        """Copy with dead nodes removed and ids renumbered."""
        live = self.live_nodes()
        remap = {i: i for i in range(NUM_INPUTS)}
        out = Circuit()
        for i, n in enumerate(self.nodes):
            nid = NUM_INPUTS + i
            if nid in live:
                remap[nid] = out.add(remap[n.a], remap[n.b], remap[n.c], n.imm)
        out.outputs = [None if o is None else remap[o] for o in self.outputs]
        return out

    def to_vlut3(self, label: str = "") -> str:
        """Emit a circuit body using `vlut3`/`vxor` with fusable outputs
        written as `*outK = vlut3(*outK, u, v, imm)`."""
        c = self.compacted()
        fus = c.fusable_outputs()
        fused_nodes = {c.outputs[k]: k for k in range(4) if fus[k]}
        names = {i: f"a{i + 1}" for i in range(NUM_INPUTS)}
        for k, o in enumerate(c.outputs):
            if o is not None and not fus[k]:
                names[o] = f"x{k + 1}"
        lines = [
            f"\t/* {c.acc_count()} ops incl. output XORs ({c.lut_count()} LUTs), "
            f"peak live {c.peak_live()}, depth {c.depth()}{' ' + label if label else ''} */"
        ]
        t = 0
        # Output accumulations are emitted right after the value they consume,
        # matching the eager-accumulation model of peak_live().
        for i, n in enumerate(c.nodes):
            nid = NUM_INPUTS + i
            if nid in fused_nodes:
                k = fused_nodes[nid]
                ops = c.effective_operands(nid)
                while len(ops) < 2:
                    ops.append(ops[0] if ops else 0)
                u, v = ops
                # Re-express f(a,b,c) as g(u,v), then out ^ g(u,v) as LOP3(out,u,v).
                imm = 0
                for j in range(8):
                    ob, ub, vb = (j >> 2) & 1, (j >> 1) & 1, j & 1
                    vals = {u: ub, v: vb}
                    fa, fb, fc = vals.get(n.a, 0), vals.get(n.b, 0), vals.get(n.c, 0)
                    g = (n.imm >> (fa << 2 | fb << 1 | fc)) & 1
                    imm |= (ob ^ g) << j
                lines.append(f"\t*out{k + 1} = vlut3(*out{k + 1}, {names[u]}, {names[v]}, 0x{imm:02x});")
                continue
            if nid not in names:
                names[nid] = f"t{t}"
                t += 1
            lines.append(
                f"\tvtype {names[nid]} = vlut3({names[n.a]}, {names[n.b]}, {names[n.c]}, 0x{n.imm:02x});"
            )
            for k, o in enumerate(c.outputs):
                if o == nid:
                    lines.append(f"\tvxor(*out{k + 1}, *out{k + 1}, {names[o]});")
        return "\n".join(lines)

    def to_c(self, name: str = "s", var: str = "x") -> str:
        """Emit CUDA C using an `lop3` helper, for inspection / benchmarking."""
        lines = [
            f"// {self.lut_count()} LOP3, peak live {self.peak_live()}, depth {self.depth()}",
            f"__device__ __forceinline__ void {name}(",
            "    vtype a1, vtype a2, vtype a3, vtype a4, vtype a5, vtype a6,",
            "    vtype *out1, vtype *out2, vtype *out3, vtype *out4) {",
        ]
        c = self.compacted()

        def ref(i):
            return f"a{i + 1}" if i < NUM_INPUTS else f"{var}{i}"

        for i, n in enumerate(c.nodes):
            nid = NUM_INPUTS + i
            lines.append(
                f"    vtype {ref(nid)} = lop3({ref(n.a)}, {ref(n.b)}, {ref(n.c)}, 0x{n.imm:02X});"
            )
        for k, o in enumerate(c.outputs):
            if o is not None:
                lines.append(f"    *out{k + 1} ^= {ref(o)};")
        lines.append("}")
        return "\n".join(lines)


def shannon_baseline(sbox: int) -> Circuit:
    """A correct but naive circuit: Shannon-expand each output on b1, b2, b3
    down to 3-input leaves over (b4, b5, b6), one LOP3 per distinct leaf and a
    LOP3 mux per split, with structural hashing across all 4 outputs.

    This is not meant to be good -- it is a guaranteed-correct upper bound and
    an end-to-end test of the evaluator.
    """
    c = Circuit()
    cache: dict = {}  # truth table -> node id
    for i, m in enumerate(INPUT_VAR_MASKS):
        cache[m] = i

    def leaf(tt: int) -> int:
        # tt depends only on b4, b5, b6: read its 8-entry truth table.
        imm = 0
        for i in range(8):
            if (tt >> i) & 1:  # row x = i has b1=b2=b3=0
                # LOP3 operand order (a, b, c) = (b4, b5, b6) -> index bits 2,1,0
                imm |= 1 << i
        if tt not in cache:
            cache[tt] = c.add(3, 4, 5, imm)
        return cache[tt]

    def build(tt: int, var: int) -> int:
        if tt in cache:
            return cache[tt]
        if var == 3:
            return leaf(tt)
        m = INPUT_VAR_MASKS[var]
        shift = 1 << (5 - var)
        # Cofactors, replicated so they're independent of `var`.
        hi = tt & m
        lo = tt & ~m & FULL
        hi = hi | (hi >> shift)
        lo = lo | (lo << shift)
        if hi == lo:
            node = build(hi, var + 1)
        else:
            node = c.add(var, build(hi, var + 1), build(lo, var + 1), IMM_MUX)
        cache[tt] = node
        return node

    c.outputs = [build(t, 0) for t in target_columns(sbox)]
    return c
