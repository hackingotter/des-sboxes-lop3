# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""In-register-match DES1 kernel with Round-15/16 early-exit, packed R1/R2
slab-invariant specialization, and SASS immediate-patching.

Key ideas:
  1. In-register ciphertext match against a known 64-bit target eliminates the
     64-plane global store (removing the 427 GB/s VRAM wall -> ALU-bound).
  2. Round-16 skip + Round-15 warp early-exit:
       In DES, R15 (B[0..31] after Round 15) equals L16 unchanged by Round 16.
       Checking 4 small Round-15 S-boxes (16 bits of R15) folds the equality
       check into the Round-15 acc LOP3 (0 extra LOP3). Across a 32-thread warp
       (1024 keys), P(any match) = 1024/2^16 = 1.56%, so 98.4% of warps return
       immediately, skipping the other 4 Round-15 S-boxes and ALL of Round 16.
       Surviving warps check the remaining 16 bits of R15; the ~1-in-2^32 full
       R15 matches (~15/s GPU-wide) are written to a tiny hit buffer for CPU
       Round-16 verification (keeping Round 16 out of the cubin completely).
  3. Slab-invariant packed R1/R2 specialization:
       We permute which 51-L key bits are fixed per slab so they pack complete
       6-bit Round-1 S-boxes (5 full S-boxes + 1 bit at L20; 4 full S-boxes + 3
       bits at L24). Collapsed R1 S-boxes emit 0 gates; R2 S-boxes with >=3
       fixed inputs emit 4 direct LOP3s; R2 S-boxes with 2 fixed inputs emit a
       12-gate fixed-topology Shannon mux. Every remaining S-box (0 fixed
       inputs) uses the 3464 circuit with polarity-only folding.
       A frozen lutmap + eliminate plan guarantees 100% identical DAG topology
       across every slab and every target ciphertext, so one nvcc-built template
       cubin per depth patches any (base, target_r15) by poking byte 9 of the
       varying LOP3.LUT instructions.

CLI:
  python scripts/des1_match_patch.py template --depth 24 --out build/des1_L24
  python scripts/des1_match_patch.py build-rt --depth 24 --out build/des1_rt_L24
  python scripts/des1_match_patch.py verify-host --depth 24
  python scripts/des1_match_patch.py verify-bytes --template build/des1_L24 --n 8
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from desboxes import desnet, lutmap  # noqa: E402
from desboxes.circuit import Circuit, lop3, lop3_support  # noqa: E402
from desboxes.sboxes import sbox_lookup  # noqa: E402
from cuda_env import ARCH, IMAGE, MISC_H  # noqa: E402
from sweep_kernel import LANE  # noqa: E402
from sweep_patch import IMM_BYTE, INSTR_BYTES, text_section  # noqa: E402

DEFAULT_ASSEMBLED = "results/cgp_s5s3/assembled.json"

_R1_SBOX_KEYS = [[desnet.round_key_index(0, s * 6 + j) for j in range(6)] for s in range(8)]


# --------------------------------------------------------------------------
# Key-bit permutation presets & Round-15 hot/cold split
# --------------------------------------------------------------------------
def load_circuits(assembled: str = DEFAULT_ASSEMBLED) -> tuple[list[Circuit], str]:
    data = json.loads((ROOT / assembled).read_text())
    circuits = [Circuit.from_dict(c) for c in data["circuits"]]
    h = hashlib.sha256(json.dumps(data["circuits"], sort_keys=True).encode()).hexdigest()[:16]
    return circuits, h


def key_layout(L: int) -> dict:
    """Partition 0..55 into fixed_bits (51-L), lane_bits (5), sec_bits (L).

    Presets pack complete Round-1 S-boxes so every R1 & R2 S-box has
    n_const in {0, 2, 3, 4, 6} (zero 1-fixed S-boxes -> 100% slab-invariant).
    """
    if L == 20:
        # 5 full R1 S-boxes (S1,S2,S5,S7,S8 = 30 bits) + bit 9 -> R2_c = [2,2,2,4,3,4,2,2]
        fixed = sorted({k for sb in (0, 1, 4, 6, 7) for k in _R1_SBOX_KEYS[sb]} | {9})
    elif L == 23:
        # 4 full R1 S-boxes (S2,S3,S5,S8 = 24 bits) + (28,34,45,51) -> R1_c=[0,6,6,0,6,2,2,6], R2_c=[2,0,0,3,3,2,3,2]
        fixed = sorted({k for sb in (1, 2, 4, 7) for k in _R1_SBOX_KEYS[sb]} | {28, 34, 45, 51})
    elif L == 24:
        # 4 full R1 S-boxes (S1,S2,S7,S8 = 24 bits) + (35,41,52) -> R1_c=[6,6,0,0,2,0,6,6], R2_c=[2,2,0,3,3,3,2,0]
        fixed = sorted({k for sb in (0, 1, 6, 7) for k in _R1_SBOX_KEYS[sb]} | {35, 41, 52})
    elif L == 25:
        # 4 full R1 S-boxes (S1,S4,S5,S8 = 24 bits) + (33,40) -> R1_c=[6,0,0,6,6,2,0,6], R2_c=[0,2,3,0,0,3,3,2]
        fixed = sorted({k for sb in (0, 3, 4, 7) for k in _R1_SBOX_KEYS[sb]} | {33, 40})
    else:
        raise ValueError(f"unsupported depth L={L} (supported: 20, 23, 24, 25)")
    assert len(fixed) == 51 - L
    fixed_set = set(fixed)
    rem = [q for q in range(56) if q not in fixed_set]
    lane = rem[:5]
    sec = rem[5:]
    assert len(lane) == 5 and len(sec) == L
    assert len(set(fixed) | set(lane) | set(sec)) == 56
    return {"L": L, "fixed": fixed, "lane": lane, "sec": sec}


def pick_hot_r15(circuits: list[Circuit], fixed_set: set[int]) -> tuple[list[int], list[int]]:
    """Choose the 4 cheapest Round-15 S-boxes (sbox + unfixed key XORs) for the hot check."""
    scored = []
    for s in range(8):
        uk = sum(desnet.round_key_index(14, s * 6 + j) not in fixed_set for j in range(6))
        scored.append((len(circuits[s].nodes) + uk, len(circuits[s].nodes), s))
    scored.sort()
    return sorted(x[2] for x in scored[:4]), sorted(x[2] for x in scored[4:])


def key_from_coords(layout: dict, base: int, section: int, lane: int) -> int:
    """Reconstruct the 56-bit PC-1 key for (base, section, lane)."""
    k = 0
    for q in layout["fixed"]:
        if (base >> q) & 1:
            k |= 1 << q
    for i, q in enumerate(layout["lane"]):
        if (lane >> i) & 1:
            k |= 1 << q
    for i, q in enumerate(layout["sec"]):
        if (section >> i) & 1:
            k |= 1 << q
    return k


def coords_from_key(layout: dict, key56: int) -> tuple[int, int, int]:
    """Split a 56-bit PC-1 key into (base_masked, section, lane)."""
    base = 0
    for q in layout["fixed"]:
        if (key56 >> q) & 1:
            base |= 1 << q
    lane = 0
    for i, q in enumerate(layout["lane"]):
        if (key56 >> q) & 1:
            lane |= 1 << i
    section = 0
    for i, q in enumerate(layout["sec"]):
        if (key56 >> q) & 1:
            section |= 1 << i
    return base, section, lane


def key_vectors(layout: dict, base: int, section: int) -> list[int]:
    """56 bitsliced 32-bit key vectors for one thread `section` inside slab `base`."""
    K = [0] * 56
    for q in layout["fixed"]:
        K[q] = 0xFFFFFFFF if (base >> q) & 1 else 0
    for i, q in enumerate(layout["lane"]):
        K[q] = LANE[i]
    for i, q in enumerate(layout["sec"]):
        K[q] = 0xFFFFFFFF if (section >> i) & 1 else 0
    return K


# --------------------------------------------------------------------------
# Slab-invariant DES1 raw netlist builder (Rounds 1..15, hot + cold split)
# --------------------------------------------------------------------------
def _eval_sbox_lut3(s: int, k_out: int, const_vals: dict, dyn_slots: list[int], dyn_pols: list[int]) -> int:
    imm = 0
    for p in range(8):
        bits = [(p >> (2 - i)) & 1 for i in range(3)]
        x = 0
        di = 0
        for j in range(6):
            if j in const_vals:
                b = const_vals[j]
            else:
                b = bits[di] ^ dyn_pols[di]
                di += 1
            x = (x << 1) | b
        if (sbox_lookup(s, x) >> (3 - k_out)) & 1:
            imm |= 1 << p
    return imm


def _eval_sbox_lut4_split(s: int, k_out: int, const_vals: dict, dyn_slots: list[int], dyn_pols: list[int]) -> tuple[int, int]:
    j0, p0 = dyn_slots[0], dyn_pols[0]
    c0 = dict(const_vals)
    c0[j0] = 0 ^ p0
    c1 = dict(const_vals)
    c1[j0] = 1 ^ p0
    return (_eval_sbox_lut3(s, k_out, c0, dyn_slots[1:], dyn_pols[1:]),
            _eval_sbox_lut3(s, k_out, c1, dyn_slots[1:], dyn_pols[1:]))


def _emit_circuit_with_pols(net: desnet.Netlist, c: Circuit, in_refs: list, tag: str) -> list:
    ids = [r[1] for r in in_refs] + [None] * len(c.nodes)
    pols = [r[2] for r in in_refs] + [0] * len(c.nodes)
    for i, g in enumerate(c.nodes):
        pa, pb, pc = pols[g.a], pols[g.b], pols[g.c]
        new_imm = 0
        for p in range(8):
            a = ((p >> 2) & 1) ^ pa
            b = ((p >> 1) & 1) ^ pb
            cc = (p & 1) ^ pc
            if (g.imm >> ((a << 2) | (b << 1) | cc)) & 1:
                new_imm |= 1 << p
        ids[6 + i] = net.add(ids[g.a], ids[g.b], ids[g.c], new_imm, tag)
    return [("n", ids[c.outputs[k]], 0) for k in range(4)]


def _xor_refs(net: desnet.Netlist, r1, r2, tag: str):
    if r1[0] == "c" and r2[0] == "c":
        return ("c", r1[1] ^ r2[1])
    if r1[0] == "c":
        return ("n", r2[1], r2[2] ^ r1[1])
    if r2[0] == "c":
        return ("n", r1[1], r1[2] ^ r2[1])
    gid = net.add(r1[1], r2[1], r2[1], desnet.XOR2, tag)
    return ("n", gid, r1[2] ^ r2[2])


def build_des1_raw(circuits: list[Circuit], layout: dict, base: int,
                   target_r15: int, pt: int = 0) -> tuple[desnet.Netlist, desnet.Netlist, list[int], list[int]]:
    """Build slab-invariant hot + cold raw netlists for DES1 Rounds 1..15.

    target_r15: 32-bit int where bit (31 - d) is target B[d] after Round 15
                (equivalently target L16 = final B[0..31] after Round 16).
    """
    fixed_set = set(layout["fixed"])
    hot_r15, cold_r15 = pick_hot_r15(circuits, fixed_set)
    tb = [(target_r15 >> (31 - d)) & 1 for d in range(32)]
    ptb = [(pt >> (63 - i)) & 1 for i in range(64)]

    hot = desnet.Netlist()
    B = [("c", ptb[i]) for i in range(64)]
    K = [("c", (base >> q) & 1) if q in fixed_set else ("n", desnet.NB + q, 0) for q in range(56)]

    def eval_sbox(net, rnd, s):
        src = 32 if rnd % 2 == 0 else 0
        in_refs = []
        for j in range(6):
            b_ref = B[src + desnet.E[s * 6 + j] - 1]
            k_ref = K[desnet.round_key_index(rnd, s * 6 + j)]
            in_refs.append(_xor_refs(net, b_ref, k_ref, f"r{rnd+1}:key"))
        const_vals = {j: r[1] for j, r in enumerate(in_refs) if r[0] == "c"}
        dyn = [(j, r[1], r[2]) for j, r in enumerate(in_refs) if r[0] == "n"]
        nc = len(const_vals)
        tag = f"r{rnd+1}:sbox"
        if nc == 6:
            x = sum(const_vals[j] << (5 - j) for j in range(6))
            y = sbox_lookup(s, x)
            return [("c", (y >> (3 - k)) & 1) for k in range(4)]
        if nc in (3, 4, 5):
            slots = [d[0] for d in dyn]
            vids = [d[1] for d in dyn]
            pols = [d[2] for d in dyn]
            leaves = vids + [vids[0]] * (3 - len(vids))
            outs = []
            for k in range(4):
                imm = _eval_sbox_lut3(s, k, const_vals, slots, pols)
                outs.append(("n", net.add(leaves[0], leaves[1], leaves[2], imm, tag), 0))
            return outs
        if nc == 2:
            slots = [d[0] for d in dyn]
            vids = [d[1] for d in dyn]
            pols = [d[2] for d in dyn]
            assert len(set(vids)) == 4
            outs = []
            for k in range(4):
                imm0, imm1 = _eval_sbox_lut4_split(s, k, const_vals, slots, pols)
                lo = net.add(vids[1], vids[2], vids[3], imm0, tag)
                hi = net.add(vids[1], vids[2], vids[3], imm1, tag)
                mx = net.add(vids[0], hi, lo, 0xCA, tag)
                outs.append(("n", mx, 0))
            return outs
        assert nc == 0, f"unexpected nc={nc} at r{rnd+1} s{s}"
        return _emit_circuit_with_pols(net, circuits[s], in_refs, tag)

    for rnd in range(14):
        dst = 0 if rnd % 2 == 0 else 32
        new_updates = {}
        for s in range(8):
            outs = eval_sbox(hot, rnd, s)
            for k in range(4):
                d = dst + desnet.P_INV[s * 4 + k]
                new_updates[d] = _xor_refs(hot, B[d], outs[k], f"r{rnd+1}:acc")
        for d, ref in new_updates.items():
            B[d] = ref

    alive = None
    for s in hot_r15:
        outs = eval_sbox(hot, 14, s)
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            br, or_ = B[d], outs[k]
            assert br[0] == "n" and or_[0] == "n"
            want = br[2] ^ or_[2] ^ tb[d]
            if alive is None:
                imm = 0xC3 if want == 0 else 0x3C  # ~(a^b) vs (a^b) over (a,b,b)
                alive = hot.add(br[1], or_[1], or_[1], imm, "r15:chk")
            else:
                imm = 0x90 if want == 0 else 0x60  # a & ~(b^c) vs a & (b^c)
                alive = hot.add(alive, br[1], or_[1], imm, "r15:chk")

    cold_dsts = [desnet.P_INV[s * 4 + k] for s in cold_r15 for k in range(4)]
    cold_r14_idxs = sorted({desnet.E[s * 6 + j] - 1 for s in cold_r15 for j in range(6)})
    export_refs = ([("n", alive, 0)]
                   + [B[32 + i] for i in cold_r14_idxs]
                   + [B[d] for d in cold_dsts])
    hot.outputs = [r[1] for r in export_refs]
    export_pols = [r[2] for r in export_refs]

    cold = desnet.Netlist()
    cold_B = [None] * 64
    for pos, r14_i in enumerate(cold_r14_idxs):
        cold_B[32 + r14_i] = ("n", 1 + pos, export_pols[1 + pos])
    off_l14 = 1 + len(cold_r14_idxs)
    for idx, d in enumerate(cold_dsts):
        cold_B[d] = ("n", off_l14 + idx, export_pols[off_l14 + idx])

    c_alive = 0  # leaf 0 = alive_hot
    for s in cold_r15:
        in_refs = []
        for j in range(6):
            b_ref = cold_B[32 + desnet.E[s * 6 + j] - 1]
            k_ref = K[desnet.round_key_index(14, s * 6 + j)]
            in_refs.append(_xor_refs(cold, b_ref, k_ref, "r15c:key"))
        outs = _emit_circuit_with_pols(cold, circuits[s], in_refs, "r15c:sbox")
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            br, or_ = cold_B[d], outs[k]
            want = br[2] ^ or_[2] ^ tb[d]
            imm = 0x90 if want == 0 else 0x60
            c_alive = cold.add(c_alive, br[1], or_[1], imm, "r15c:chk")
    cold.outputs = [c_alive]
    return hot, cold, hot_r15, cold_r15


# --------------------------------------------------------------------------
# Frozen-topology lutmap + eliminate plan (guaranteed slab-invariant)
# --------------------------------------------------------------------------
def _full_support_imm(a: int, b: int, c: int) -> int:
    if a != b and a != c and b != c:
        return 0x96  # a ^ b ^ c
    if a == b and b == c:
        return 0xF0  # a
    if b == c or a == c:
        return 0x3C  # a ^ b
    return 0x5A      # a == b -> a ^ c


def make_opt_plan(sample_net: desnet.Netlist) -> dict:
    """Compute a frozen (used, steps, keep) plan assuming full support on all
    distinct fanins, so replaying it yields identical topology for every slab."""
    L = sample_net.num_leaves
    canon = desnet.Netlist(outputs=list(sample_net.outputs))
    for (a, b, c, _), tag in zip(sample_net.gates, sample_net.tag):
        canon.add(a, b, c, _full_support_imm(a, b, c), tag)
    used = lutmap.map_netlist(canon)
    mapped = lutmap.mapped_netlist(canon, used)
    gates = list(mapped.gates)
    alive = [True] * len(gates)
    outs = set(mapped.outputs)
    cons = {}
    for i, g in enumerate(gates):
        for x in lutmap._eff(g):
            cons.setdefault(x, set()).add(L + i)
    steps = []
    changed = True
    while changed:
        changed = False
        for i in range(len(gates)):
            n = L + i
            if not alive[i] or n in outs:
                continue
            cs = sorted(cons.get(n, ()))
            sn = set(lutmap._eff(gates[i]))
            if all(len((set(lutmap._eff(gates[c - L])) - {n}) | sn) <= 3 for c in cs):
                rec = []
                for c in cs:
                    old = set(lutmap._eff(gates[c - L]))
                    sup = tuple(sorted((old - {n}) | sn))
                    rec.append([c - L, list(sup)])
                    leaves = list(sup) + [sup[0]] * (3 - len(sup))
                    gates[c - L] = (*leaves, _full_support_imm(*leaves))
                    for x in old - set(sup):
                        cons[x].discard(c)
                    for x in sup:
                        cons.setdefault(x, set()).add(c)
                for x in sn:
                    cons[x].discard(n)
                alive[i] = False
                cons.pop(n, None)
                steps.append([i, rec])
                changed = True
    keep = [i for i in range(len(gates)) if alive[i] and (L + i in outs or cons.get(L + i))]
    return {
        "used": {str(k): list(v) for k, v in used.items()},
        "steps": steps,
        "keep": keep,
    }


def apply_opt_plan(raw_net: desnet.Netlist, plan: dict) -> desnet.Netlist:
    used = {int(k): tuple(v) for k, v in plan["used"].items()}
    mapped = lutmap.mapped_netlist(raw_net, used)
    L = mapped.num_leaves
    gates = list(mapped.gates)
    tags = list(mapped.tag)
    for vic_i, rec in plan["steps"]:
        vic_n = L + vic_i
        va, vb, vc, vimm = gates[vic_i]
        for con_i, sup in rec:
            ca, cb, cc, cimm = gates[con_i]
            pats = (0xF0, 0xCC, 0xAA)
            val = {l: pats[idx] for idx, l in enumerate(sup)}
            val[vic_n] = lop3(val[va], val[vb], val[vc], vimm)
            new_imm = lop3(val[ca], val[cb], val[cc], cimm) & 0xFF
            leaves = list(sup) + [sup[0]] * (3 - len(sup))
            gates[con_i] = (*leaves, new_imm)
    out = desnet.Netlist()
    new = {i: i for i in range(L)}
    for i in plan["keep"]:
        a, b, c, imm = gates[i]
        new[L + i] = out.add(new[a], new[b], new[c], imm, tags[i])
    out.outputs = [new[o] for o in mapped.outputs]
    return out


# --------------------------------------------------------------------------
# CUDA source generators (patched specialized + runtime-offset baseline)
# --------------------------------------------------------------------------
def des1_match_source(hopt: desnet.Netlist, copt: desnet.Netlist, layout: dict,
                      func: str = "des1_match") -> str:
    """Emit specialized in-register-match DES1 CUDA kernel (Rounds 1..15)."""
    L_leaves = hopt.num_leaves

    def href(x):
        if x < desnet.NB:
            raise AssertionError(f"unexpected B leaf {x} in specialized DES1")
        if x < L_leaves:
            return f"K{x - desnet.NB}"
        return f"t{x - L_leaves}"

    n_r14 = len(hopt.outputs) - 1 - 16
    def cref(x):
        if x == 0:
            return "alive"
        if 1 <= x <= n_r14:
            return f"r14_{x - 1}"
        if n_r14 + 1 <= x <= n_r14 + 16:
            return f"l14_{x - (n_r14 + 1)}"
        if desnet.NB <= x < L_leaves:
            return f"K{x - desnet.NB}"
        return f"c{x - L_leaves}"

    used_k = ({x - desnet.NB for g in hopt.gates for x in g[:3] if desnet.NB <= x < L_leaves} |
              {x - desnet.NB for g in copt.gates for x in g[:3] if desnet.NB <= x < L_leaves})
    lane_map = {q: i for i, q in enumerate(layout["lane"])}
    sec_map = {q: i for i, q in enumerate(layout["sec"])}

    kdefs = []
    for q in sorted(used_k):
        if q in lane_map:
            kdefs.append(f"\tconst vtype K{q} = 0x{LANE[lane_map[q]]:08x}u;")
        elif q in sec_map:
            sh = sec_map[q]
            if sh == 0:
                kdefs.append(f"\tconst vtype K{q} = -(vtype)(section & 1u);")
            else:
                kdefs.append(f"\tconst vtype K{q} = -(vtype)((section >> {sh}) & 1u);")
        else:
            raise AssertionError(f"fixed key bit {q} remained live!")

    hbody = [f"\tvtype t{i} = lut3({href(a)}, {href(b)}, {href(c)}, 0x{imm:02x});"
             for i, (a, b, c, imm) in enumerate(hopt.gates)]

    # Bind hot outputs
    bind = [f"\tvtype alive = {href(hopt.outputs[0])};"]
    for i in range(n_r14):
        bind.append(f"\tvtype r14_{i} = {href(hopt.outputs[1 + i])};")
    for i in range(16):
        bind.append(f"\tvtype l14_{i} = {href(hopt.outputs[1 + n_r14 + i])};")

    cbody = [f"\t\tvtype c{i} = lut3({cref(a)}, {cref(b)}, {cref(c)}, 0x{imm:02x});"
             for i, (a, b, c, imm) in enumerate(copt.gates)]
    cbody.append(f"\t\tuint hit = {cref(copt.outputs[0])};")

    return MISC_H + f"""
__kernel void {func}(uint *hit_count, uint *hits, uint max_hits)
{{
\tuint section = (uint)blockIdx.x * (uint)blockDim.x + (uint)threadIdx.x;
{chr(10).join(kdefs)}
{chr(10).join(hbody)}
{chr(10).join(bind)}
\tif (__any_sync(0xffffffffu, alive)) {{
{chr(10).join(cbody)}
\t\tif (hit) {{
\t\t\tuint idx = atomicAdd(hit_count, 1u);
\t\t\tif (idx < max_hits) {{
\t\t\t\thits[idx * 2u] = section;
\t\t\t\thits[idx * 2u + 1u] = hit;
\t\t\t}}
\t\t}}
\t}}
}}
"""


def des1_match_rt_source(circuits: list[Circuit], L: int, func: str = "des1_match_rt") -> str:
    """Unspecialized runtime-offset DES1 in-register-match kernel (1 cubin forever).

    Still uses zero-plaintext Round-1 folding + Round-15/16 warp early-exit,
    but takes `base` (all 51-L prefix key bits) and `target_r15` as runtime args.
    """
    layout = key_layout(L)
    # Build unspecialized (empty fixed_set) zero-pt DES1 Rounds 1..15 with hot/cold split
    hot_r15, cold_r15 = pick_hot_r15(circuits, set())
    hot = desnet.Netlist()
    B = [("c", 0) for _ in range(64)]
    K = [("n", desnet.NB + q, 0) for q in range(56)]

    def eval_sbox(net, rnd, s):
        src = 32 if rnd % 2 == 0 else 0
        in_refs = [_xor_refs(net, B[src + desnet.E[s * 6 + j] - 1],
                             K[desnet.round_key_index(rnd, s * 6 + j)], f"r{rnd+1}:key")
                   for j in range(6)]
        return _emit_circuit_with_pols(net, circuits[s], in_refs, f"r{rnd+1}:sbox")

    for rnd in range(14):
        dst = 0 if rnd % 2 == 0 else 32
        upd = {}
        for s in range(8):
            outs = eval_sbox(hot, rnd, s)
            for k in range(4):
                d = dst + desnet.P_INV[s * 4 + k]
                upd[d] = _xor_refs(hot, B[d], outs[k], f"r{rnd+1}:acc")
        for d, r in upd.items():
            B[d] = r

    # In Round 15 hot: output the 16 raw R15 bits (B[d] ^ sbox_out), compare against runtime target_r15
    hot_dsts = []
    hot_r15_nodes = []
    for s in hot_r15:
        outs = eval_sbox(hot, 14, s)
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            r = _xor_refs(hot, B[d], outs[k], "r15:acc")
            assert r[0] == "n" and r[2] == 0
            hot_dsts.append(d)
            hot_r15_nodes.append(r[1])

    cold_dsts = [desnet.P_INV[s * 4 + k] for s in cold_r15 for k in range(4)]
    hot.outputs = hot_r15_nodes + [B[32 + i][1] for i in range(32)] + [B[d][1] for d in cold_dsts]
    hopt = lutmap.eliminate(lutmap.mapped_netlist(hot, lutmap.map_netlist(hot)))

    cold = desnet.Netlist()
    cold_B = [None] * 64
    for i in range(32):
        cold_B[32 + i] = ("n", 1 + i, 0)
    for idx, d in enumerate(cold_dsts):
        cold_B[d] = ("n", 33 + idx, 0)
    cold_r15_nodes = []
    for s in cold_r15:
        in_refs = [_xor_refs(cold, cold_B[32 + desnet.E[s * 6 + j] - 1],
                             K[desnet.round_key_index(14, s * 6 + j)], "r15c:key")
                   for j in range(6)]
        outs = _emit_circuit_with_pols(cold, circuits[s], in_refs, "r15c:sbox")
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            r = _xor_refs(cold, cold_B[d], outs[k], "r15c:acc")
            cold_r15_nodes.append(r[1])
    cold.outputs = cold_r15_nodes
    copt = lutmap.eliminate(lutmap.mapped_netlist(cold, lutmap.map_netlist(cold)))

    L_leaves = hopt.num_leaves
    lane_map = {q: i for i, q in enumerate(layout["lane"])}
    sec_map = {q: i for i, q in enumerate(layout["sec"])}

    def href(x):
        return f"K{x - desnet.NB}" if x < L_leaves else f"t{x - L_leaves}"

    def cref(x):
        if 1 <= x <= 32:
            return f"r14_{x - 1}"
        if 33 <= x <= 48:
            return f"l14_{x - 33}"
        if desnet.NB <= x < L_leaves:
            return f"K{x - desnet.NB}"
        return f"c{x - L_leaves}"

    kdefs = []
    for q in range(56):
        if q in lane_map:
            kdefs.append(f"\tconst vtype K{q} = 0x{LANE[lane_map[q]]:08x}u;")
        elif q in sec_map:
            sh = sec_map[q]
            kdefs.append(f"\tconst vtype K{q} = -(vtype)((section >> {sh}) & 1u);")
        else:
            kdefs.append(f"\tconst vtype K{q} = -(vtype)((base >> {q}ULL) & 1ULL);")

    hbody = [f"\tvtype t{i} = lut3({href(a)}, {href(b)}, {href(c)}, 0x{imm:02x});"
             for i, (a, b, c, imm) in enumerate(hopt.gates)]

    chk_hot = ["\tvtype alive = 0xffffffffu;"]
    for idx, d in enumerate(hot_dsts):
        sh = 31 - d
        chk_hot.append(f"\t{{ vtype tb = -(vtype)((target_r15 >> {sh}) & 1u); "
                       f"alive = lut3(alive, {href(hopt.outputs[idx])}, tb, 0x90); }}")

    bind = []
    for i in range(32):
        bind.append(f"\tvtype r14_{i} = {href(hopt.outputs[16 + i])};")
    for i in range(16):
        bind.append(f"\tvtype l14_{i} = {href(hopt.outputs[48 + i])};")

    cbody = [f"\t\tvtype c{i} = lut3({cref(a)}, {cref(b)}, {cref(c)}, 0x{imm:02x});"
             for i, (a, b, c, imm) in enumerate(copt.gates)]
    for idx, d in enumerate(cold_dsts):
        sh = 31 - d
        cbody.append(f"\t\t{{ vtype tb = -(vtype)((target_r15 >> {sh}) & 1u); "
                     f"alive = lut3(alive, {cref(copt.outputs[idx])}, tb, 0x90); }}")

    return MISC_H + f"""
__kernel void {func}(uint *hit_count, uint *hits, uint max_hits,
                     unsigned long long base, uint target_r15)
{{
\tuint section = (uint)blockIdx.x * (uint)blockDim.x + (uint)threadIdx.x;
{chr(10).join(kdefs)}
{chr(10).join(hbody)}
{chr(10).join(chk_hot)}
{chr(10).join(bind)}
\tif (__any_sync(0xffffffffu, alive)) {{
{chr(10).join(cbody)}
\t\tif (alive) {{
\t\t\tuint idx = atomicAdd(hit_count, 1u);
\t\t\tif (idx < max_hits) {{
\t\t\t\thits[idx * 2u] = section;
\t\t\t\thits[idx * 2u + 1u] = alive;
\t\t\t}}
\t\t}}
\t}}
}}
""", len(hopt.gates) + 16, len(copt.gates) + 16


# --------------------------------------------------------------------------
# Calibration helpers: non-degenerate same-support immediate sampling
# --------------------------------------------------------------------------
def _same_support_imms(a: int, b: int, c: int) -> list[int]:
    """All 8-bit LOP3 immediates whose effective support equals the distinct
    operand slots of (a, b, c) — so ptxas never folds away or alters the gate."""
    # Canonical slot occupancy: which of the 3 slots are distinct?
    if a != b and a != c and b != c:
        want = (True, True, True)
        return [i for i in range(256) if lop3_support(i) == want]
    if b == c and a != b:
        # 2-var function of (a, b) with c==b: keep only imms independent of slot2, depending on 0 & 1
        return [i for i in range(256) if lop3_support(i) == (True, True, False)]
    if a == c and a != b:
        return [i for i in range(256) if lop3_support(i) == (True, True, False)]
    if a == b and b != c:
        return [i for i in range(256) if lop3_support(i) == (False, True, True)]
    return [0xF0, 0x0F]


def _compile_cu_batch(sources: dict[str, str], workdir: Path) -> tuple[dict[str, bytes], dict[str, str]]:
    """Compile a batch of CUDA sources in one docker run; return (cubins, ptxas_logs)."""
    workdir.mkdir(parents=True, exist_ok=True)
    cmds = []
    for tag, src in sources.items():
        d = workdir / "src" / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "k.cu").write_text(src)
        cmds.append(f"(cd /work/src/{tag} && nvcc -arch={ARCH} -cubin -O3 -Xptxas=-v -I. "
                    f"-o ../../{tag}.cubin k.cu > ptxas.txt 2>&1) &")
    subprocess.run(["docker", "run", "--rm", "-v", f"{workdir}:/work", IMAGE, "sh", "-c",
                    "\n".join(cmds) + "\nwait"], check=True)
    cubins, logs = {}, {}
    for tag in sources:
        cb = workdir / f"{tag}.cubin"
        log = (workdir / "src" / tag / "ptxas.txt").read_text()
        if not cb.exists():
            raise RuntimeError(f"{tag}: compile failed\n{log[-2000:]}")
        cubins[tag] = cb.read_bytes()
        logs[tag] = log
    return cubins, logs


# --------------------------------------------------------------------------
# Template (build / save / load / patch)
# --------------------------------------------------------------------------
_PERMS = list(itertools.permutations((0, 1, 2)))


def _permute_imm(imm: int, perm: tuple[int, int, int]) -> int:
    """Remap an 8-bit LOP3 truth table when ptxas permutes operands (a, b, c).
    new slot s receives old operand perm[s]."""
    if perm == (0, 1, 2):
        return imm
    out = 0
    for p in range(8):
        new_bits = ((p >> 2) & 1, (p >> 1) & 1, p & 1)
        old = [0, 0, 0]
        for s in range(3):
            old[perm[s]] = new_bits[s]
        if (imm >> ((old[0] << 2) | (old[1] << 1) | old[2])) & 1:
            out |= 1 << p
    return out


_PERM_LUT = [[_permute_imm(i, p) for i in range(256)] for p in _PERMS]


def _full_r1_sboxes(layout: dict) -> list[int]:
    fset = set(layout["fixed"])
    return [s for s in range(8) if all(desnet.round_key_index(0, s * 6 + j) in fset for j in range(6))]


def _derived_C(layout: dict, full_r1: list[int], base: int, target_r15: int) -> list[int]:
    """Derived constant bits C = [K_fix..., R1_const_outs..., target_r15_bits...]."""
    C = [(base >> q) & 1 for q in layout["fixed"]]
    for s in full_r1:
        x = 0
        for j in range(6):
            x = (x << 1) | ((base >> desnet.round_key_index(0, s * 6 + j)) & 1)
        y = sbox_lookup(s, x)
        C.extend(((y >> 3) & 1, (y >> 2) & 1, (y >> 1) & 1, y & 1))
    C.extend((target_r15 >> (31 - d)) & 1 for d in range(32))
    return C


def _imms_from_C(circuits: list[Circuit], layout: dict, full_r1: list[int],
                 hplan: dict, cplan: dict, C: list[int]) -> list[int]:
    """Evaluate final (hot + cold) gate immediates directly from derived bit vector C."""
    fixed = layout["fixed"]
    fixed_set = set(fixed)
    nf = len(fixed)
    nr1 = 4 * len(full_r1)
    k_val = {q: C[i] for i, q in enumerate(fixed)}
    r1_val = {}
    idx = nf
    for s in full_r1:
        for k in range(4):
            r1_val[(s, k)] = C[idx]
            idx += 1
    tb = C[nf + nr1: nf + nr1 + 32]
    hot_r15, cold_r15 = pick_hot_r15(circuits, fixed_set)

    hot = desnet.Netlist()
    B = [("c", 0) for _ in range(64)]
    K = [("c", k_val[q]) if q in fixed_set else ("n", desnet.NB + q, 0) for q in range(56)]

    def eval_sbox(net, rnd, s):
        src = 32 if rnd % 2 == 0 else 0
        in_refs = [_xor_refs(net, B[src + desnet.E[s * 6 + j] - 1],
                             K[desnet.round_key_index(rnd, s * 6 + j)], "")
                   for j in range(6)]
        const_vals = {j: r[1] for j, r in enumerate(in_refs) if r[0] == "c"}
        dyn = [(j, r[1], r[2]) for j, r in enumerate(in_refs) if r[0] == "n"]
        nc = len(const_vals)
        if nc == 6:
            return [("c", r1_val[(s, k)]) for k in range(4)]
        if nc in (3, 4, 5):
            slots, vids, pols = [d[0] for d in dyn], [d[1] for d in dyn], [d[2] for d in dyn]
            leaves = vids + [vids[0]] * (3 - len(vids))
            return [("n", net.add(leaves[0], leaves[1], leaves[2],
                                  _eval_sbox_lut3(s, k, const_vals, slots, pols), ""), 0)
                    for k in range(4)]
        if nc == 2:
            slots, vids, pols = [d[0] for d in dyn], [d[1] for d in dyn], [d[2] for d in dyn]
            outs = []
            for k in range(4):
                imm0, imm1 = _eval_sbox_lut4_split(s, k, const_vals, slots, pols)
                lo = net.add(vids[1], vids[2], vids[3], imm0, "")
                hi = net.add(vids[1], vids[2], vids[3], imm1, "")
                outs.append(("n", net.add(vids[0], hi, lo, 0xCA, ""), 0))
            return outs
        return _emit_circuit_with_pols(net, circuits[s], in_refs, "")

    for rnd in range(14):
        dst = 0 if rnd % 2 == 0 else 32
        upd = {}
        for s in range(8):
            outs = eval_sbox(hot, rnd, s)
            for k in range(4):
                d = dst + desnet.P_INV[s * 4 + k]
                upd[d] = _xor_refs(hot, B[d], outs[k], "")
        for d, r in upd.items():
            B[d] = r

    alive = None
    for s in hot_r15:
        outs = eval_sbox(hot, 14, s)
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            br, or_ = B[d], outs[k]
            want = br[2] ^ or_[2] ^ tb[d]
            if alive is None:
                alive = hot.add(br[1], or_[1], or_[1], 0xC3 if want == 0 else 0x3C, "")
            else:
                alive = hot.add(alive, br[1], or_[1], 0x90 if want == 0 else 0x60, "")

    cold_dsts = [desnet.P_INV[s * 4 + k] for s in cold_r15 for k in range(4)]
    cold_r14_idxs = sorted({desnet.E[s * 6 + j] - 1 for s in cold_r15 for j in range(6)})
    export_refs = [("n", alive, 0)] + [B[32 + i] for i in cold_r14_idxs] + [B[d] for d in cold_dsts]
    hot.outputs = [r[1] for r in export_refs]
    export_pols = [r[2] for r in export_refs]

    cold = desnet.Netlist()
    cold_B = [None] * 64
    for pos, r14_i in enumerate(cold_r14_idxs):
        cold_B[32 + r14_i] = ("n", 1 + pos, export_pols[1 + pos])
    off_l14 = 1 + len(cold_r14_idxs)
    for i, d in enumerate(cold_dsts):
        cold_B[d] = ("n", off_l14 + i, export_pols[off_l14 + i])

    c_alive = 0
    for s in cold_r15:
        in_refs = [_xor_refs(cold, cold_B[32 + desnet.E[s * 6 + j] - 1],
                             K[desnet.round_key_index(14, s * 6 + j)], "")
                   for j in range(6)]
        outs = _emit_circuit_with_pols(cold, circuits[s], in_refs, "")
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            br, or_ = cold_B[d], outs[k]
            want = br[2] ^ or_[2] ^ tb[d]
            c_alive = cold.add(c_alive, br[1], or_[1], 0x90 if want == 0 else 0x60, "")
    cold.outputs = [c_alive]

    ho = apply_opt_plan(hot, hplan)
    co = apply_opt_plan(cold, cplan)
    return [g[3] for g in ho.gates] + [g[3] for g in co.gates]


_FW = {}


def _fw_init(assembled, layout, full_r1, hplan, cplan):
    _FW["circuits"], _ = load_circuits(assembled)
    _FW["layout"] = layout
    _FW["full_r1"] = full_r1
    _FW["hplan"] = hplan
    _FW["cplan"] = cplan


def _fw_eval(C):
    return _imms_from_C(_FW["circuits"], _FW["layout"], _FW["full_r1"],
                        _FW["hplan"], _FW["cplan"], C)


class FastPatchTable:
    """Sub-millisecond per-slab patcher via flat derived-bit LUTs (pre-permuted)."""

    def __init__(self, layout: dict, full_r1: list[int], entries: list[tuple[int, tuple[int, ...], bytes]]):
        self.layout = layout
        self.full_r1 = full_r1
        self.entries = entries  # [(file_off, dep_C_indices, perm_lut_bytes)]
        # Pre-split by arity for tight inner loops
        self._s1 = [(off, d[0], lut) for off, d, lut in entries if len(d) == 1]
        self._s2 = [(off, d[0], d[1], lut) for off, d, lut in entries if len(d) == 2]
        self._s3 = [(off, d[0], d[1], d[2], lut) for off, d, lut in entries if len(d) == 3]
        self._sn = [(off, d, lut) for off, d, lut in entries if len(d) > 3]
        self._r1_key_idx = [[desnet.round_key_index(0, s * 6 + j) for j in range(6)] for s in full_r1]

    def patch_into(self, buf: bytearray, base: int, target_r15: int) -> bytearray:
        C = [(base >> q) & 1 for q in self.layout["fixed"]]
        for s, ks in zip(self.full_r1, self._r1_key_idx):
            x = (((base >> ks[0]) & 1) << 5 | ((base >> ks[1]) & 1) << 4 |
                 ((base >> ks[2]) & 1) << 3 | ((base >> ks[3]) & 1) << 2 |
                 ((base >> ks[4]) & 1) << 1 | ((base >> ks[5]) & 1))
            y = sbox_lookup(s, x)
            C.extend(((y >> 3) & 1, (y >> 2) & 1, (y >> 1) & 1, y & 1))
        C.extend((target_r15 >> (31 - d)) & 1 for d in range(32))

        for off, b0, lut in self._s1:
            buf[off] = lut[C[b0]]
        for off, b0, b1, lut in self._s2:
            buf[off] = lut[(C[b0] << 1) | C[b1]]
        for off, b0, b1, b2, lut in self._s3:
            buf[off] = lut[(C[b0] << 2) | (C[b1] << 1) | C[b2]]
        for off, deps, lut in self._sn:
            idx = 0
            for b in deps:
                idx = (idx << 1) | C[b]
            buf[off] = lut[idx]
        return buf

    def to_dict(self) -> dict:
        return {
            "full_r1": self.full_r1,
            "entries": [[off, list(d), lut.hex()] for off, d, lut in self.entries],
        }

    @classmethod
    def from_dict(cls, layout: dict, d: dict) -> "FastPatchTable":
        entries = [(off, tuple(deps), bytes.fromhex(h)) for off, deps, h in d["entries"]]
        return cls(layout, d["full_r1"], entries)

    @classmethod
    def build(cls, tpl: "Des1Template", workers: int | None = None) -> "FastPatchTable":
        t0 = time.perf_counter()
        layout = tpl.layout
        full_r1 = _full_r1_sboxes(layout)
        nc = len(layout["fixed"]) + 4 * len(full_r1) + 32
        rng = random.Random(31415 + tpl.L)

        # 1. Discover exact C-bit dependencies per varying gate via 4 random probes
        probes = [[rng.randint(0, 1) for _ in range(nc)] for _ in range(4)]
        jobs = []
        for C in probes:
            jobs.append(C)
            for bi in range(nc):
                C1 = list(C)
                C1[bi] ^= 1
                jobs.append(C1)
        with ProcessPoolExecutor(max_workers=workers, initializer=_fw_init,
                                 initargs=(tpl.assembled, layout, full_r1, tpl.hplan, tpl.cplan)) as ex:
            vecs = list(ex.map(_fw_eval, jobs, chunksize=8))

        site_gis = [gi for _, gi, _ in tpl.sites]
        deps_by_gi = {gi: set() for gi in site_gis}
        stride = 1 + nc
        for pi in range(len(probes)):
            v0 = vecs[pi * stride]
            for bi in range(nc):
                v1 = vecs[pi * stride + 1 + bi]
                for gi in site_gis:
                    if v0[gi] != v1[gi]:
                        deps_by_gi[gi].add(bi)

        # 2. Tabulate every site over its dep tuple (group by unique dep tuple!)
        by_dep = {}
        for off, gi, pi in tpl.sites:
            d = tuple(sorted(deps_by_gi[gi]))
            by_dep.setdefault(d, []).append((off, gi, pi))

        # Random pool fills all small tables quickly; synthesize exact combos for gaps
        tables = {gi: bytearray(1 << len(deps_by_gi[gi])) for gi in site_gis}
        filled = {gi: set() for gi in site_gis}

        def record(C, v):
            for d, group in by_dep.items():
                idx = 0
                for b in d:
                    idx = (idx << 1) | C[b]
                for _, gi, _ in group:
                    if idx not in filled[gi]:
                        tables[gi][idx] = v[gi]
                        filled[gi].add(idx)

        for C, v in zip(jobs, vecs):
            record(C, v)

        # Pack missing combinations across non-overlapping dep-sets into shared C vectors
        missing_jobs = []
        for d, group in sorted(by_dep.items(), key=lambda kv: -len(kv[0])):
            rep_gi = group[0][1]
            need = [m for m in range(1 << len(d)) if m not in filled[rep_gi]]
            if not need:
                continue
            for m in need:
                C = [0] * nc
                k = len(d)
                for bit_i, bi in enumerate(d):
                    C[bi] = (m >> (k - 1 - bit_i)) & 1
                missing_jobs.append(C)

        if missing_jobs:
            with ProcessPoolExecutor(max_workers=workers, initializer=_fw_init,
                                     initargs=(tpl.assembled, layout, full_r1, tpl.hplan, tpl.cplan)) as ex:
                mvecs = list(ex.map(_fw_eval, missing_jobs, chunksize=8))
            for C, v in zip(missing_jobs, mvecs):
                record(C, v)

        entries = []
        for off, gi, pi in tpl.sites:
            d = tuple(sorted(deps_by_gi[gi]))
            assert len(filled[gi]) == (1 << len(d)), f"gi {gi} incomplete: {len(filled[gi])}/{1 << len(d)}"
            plut = _PERM_LUT[pi]
            permuted = bytes(plut[b] for b in tables[gi])
            entries.append((off, d, permuted))

        ft = cls(layout, full_r1, entries)

        # 3. Verify 100% bit-exact against slow ground truth on 64 random (base, target_r15)
        buf = bytearray(tpl.cubin)
        for _ in range(64):
            b = rng.getrandbits(56)
            tr = rng.getrandbits(32)
            ft.patch_into(buf, b, tr)
            if bytes(buf) != tpl.patch(b, tr):
                raise RuntimeError(f"FastPatchTable mismatch at base={b:#x} tgt={tr:#x}")

        tot_bytes = sum(len(lut) for _, _, lut in entries)
        print(f"  FastPatchTable L{tpl.L}: {len(entries)} sites, {tot_bytes/1024:.1f} KB LUT, "
              f"verified 64/64 exact in {time.perf_counter()-t0:.1f}s", flush=True)
        return ft


class Des1Template:
    """One compiled template cubin for a fixed depth L; patches any (base, target_r15)."""

    def __init__(self, cubin: bytes, func: str, L: int, layout: dict, toff: int,
                 sites: list[tuple[int, int, int]], hplan: dict, cplan: dict,
                 n_hot: int, assembled: str, set_hash: str,
                 fast: FastPatchTable | None = None):
        self.cubin = cubin
        self.func = func
        self.L = L
        self.layout = layout
        self.toff = toff
        self.sites = sites          # [(file_byte_offset, combined_gate_idx, perm_idx)]
        self.hplan = hplan
        self.cplan = cplan
        self.n_hot = n_hot
        self.assembled = assembled
        self.set_hash = set_hash
        self.fast = fast
        self._circuits, _ = load_circuits(assembled)

    def imms(self, base: int, target_r15: int, pt: int = 0) -> list[int]:
        hot, cold, _, _ = build_des1_raw(self._circuits, self.layout, base, target_r15, pt)
        hopt = apply_opt_plan(hot, self.hplan)
        copt = apply_opt_plan(cold, self.cplan)
        return [g[3] for g in hopt.gates] + [g[3] for g in copt.gates]

    def patch(self, base: int, target_r15: int, pt: int = 0) -> bytes:
        if self.fast is not None and pt == 0:
            return bytes(self.fast.patch_into(bytearray(self.cubin), base, target_r15))
        iv = self.imms(base, target_r15, pt)
        buf = bytearray(self.cubin)
        for off, gi, pi in self.sites:
            buf[off] = _PERM_LUT[pi][iv[gi]]
        return bytes(buf)

    def patch_into(self, buf: bytearray, base: int, target_r15: int, pt: int = 0) -> bytearray:
        if self.fast is not None and pt == 0:
            return self.fast.patch_into(buf, base, target_r15)
        iv = self.imms(base, target_r15, pt)
        for off, gi, pi in self.sites:
            buf[off] = _PERM_LUT[pi][iv[gi]]
        return buf

    def save(self, outdir: Path):
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "template.cubin").write_bytes(self.cubin)
        meta = {
            "func": self.func, "L": self.L, "layout": self.layout,
            "toff": self.toff, "sites": self.sites,
            "hplan": self.hplan, "cplan": self.cplan, "n_hot": self.n_hot,
            "assembled": self.assembled, "set_hash": self.set_hash,
            "fast": self.fast.to_dict() if self.fast is not None else None,
        }
        (outdir / "template.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, outdir: Path) -> "Des1Template":
        meta = json.loads((outdir / "template.json").read_text())
        cubin = (outdir / "template.cubin").read_bytes()
        fast = FastPatchTable.from_dict(meta["layout"], meta["fast"]) if meta.get("fast") else None
        return cls(cubin, meta["func"], meta["L"], meta["layout"], meta["toff"],
                   [tuple(s) for s in meta["sites"]], meta["hplan"], meta["cplan"],
                   meta["n_hot"], meta["assembled"], meta["set_hash"], fast=fast)


def build_template(assembled: str, L: int, n_calib: int, workdir: Path,
                   func: str = "des1_match") -> Des1Template:
    circuits, set_hash = load_circuits(assembled)
    layout = key_layout(L)
    t0 = time.perf_counter()

    # Build canonical opt plan
    hot0, cold0, hr, cr = build_des1_raw(circuits, layout, 0, 0)
    hplan = make_opt_plan(hot0)
    cplan = make_opt_plan(cold0)
    hopt0 = apply_opt_plan(hot0, hplan)
    copt0 = apply_opt_plan(cold0, cplan)
    n_hot, n_cold = len(hopt0.gates), len(copt0.gates)
    n_tot = n_hot + n_cold
    print(f"DES1 L{L}: hot={n_hot} LOP3, cold={n_cold} LOP3, total={n_tot} LOP3 "
          f"(hot_r15={hr}, cold_r15={cr})", flush=True)

    # Probe 32 random (base, target_r15) pairs to find which gates ever vary
    rng = random.Random(12345 + L)
    sample_imms = []
    for _ in range(32):
        b = rng.getrandbits(56)
        tr = rng.getrandbits(32)
        h, c, _, _ = build_des1_raw(circuits, layout, b, tr)
        ho, co = apply_opt_plan(h, hplan), apply_opt_plan(c, cplan)
        sample_imms.append([g[3] for g in ho.gates] + [g[3] for g in co.gates])

    varying = [gi for gi in range(n_tot) if len({v[gi] for v in sample_imms}) > 1]
    print(f"  varying gates across random (base, target): {len(varying)}/{n_tot}", flush=True)

    # Build calibration immediate vectors:
    #   Ensure no two gates sharing the same (section, a, b, c) operand triple
    #   ever receive the same imm in any calibration build (preventing nvcc CSE
    #   from merging two Round-2 cofactors and shifting SASS offsets).
    all_gates = list(hopt0.gates) + list(copt0.gates)
    pools = {}
    for gi in varying:
        a, b, c, _ = all_gates[gi]
        pools[gi] = _same_support_imms(a, b, c)

    def _make_noncolliding(choose_fn):
        used_by_key = {}
        vec = []
        for gi, (a, b, c, imm) in enumerate(all_gates):
            part = 0 if gi < n_hot else 1
            key = (part, tuple(sorted((a, b, c))))
            taken = used_by_key.setdefault(key, set())
            if gi not in pools:
                vec.append(imm)
                taken.add(imm)
            else:
                val = choose_fn(gi, imm, taken)
                vec.append(val)
                taken.add(val)
        return vec

    base_imms = _make_noncolliding(
        lambda gi, imm, taken: imm if (imm in pools[gi] and imm not in taken)
        else next(v for v in pools[gi] if v not in taken)
    )

    cal_vecs = [base_imms]
    for ci in range(n_calib):
        def _pick(gi, _imm, taken):
            cands = [v for v in pools[gi] if v not in taken]
            return rng.choice(cands)
        cal_vecs.append(_make_noncolliding(_pick))

    # Emit CUDA sources for all calibration vectors and compile in one Docker run
    sources = {}
    for ci, vec in enumerate(cal_vecs):
        ho = desnet.Netlist(
            gates=[(a, b, c, vec[i]) for i, (a, b, c, _) in enumerate(hopt0.gates)],
            outputs=list(hopt0.outputs), tag=list(hopt0.tag))
        co = desnet.Netlist(
            gates=[(a, b, c, vec[n_hot + i]) for i, (a, b, c, _) in enumerate(copt0.gates)],
            outputs=list(copt0.outputs), tag=list(copt0.tag))
        sources[f"cal_{ci:02d}"] = des1_match_source(ho, co, layout, func)

    print(f"  compiling {len(sources)} calibration cubins in Docker ...", flush=True)
    cubins, logs = _compile_cu_batch(sources, workdir)
    # Print ptxas register/spill summary for template
    for line in logs["cal_00"].splitlines():
        if "Used " in line or "spill" in line or "cmem" in line:
            print(f"    ptxas: {line.strip()}", flush=True)

    template = cubins["cal_00"]
    toff, tsize = text_section(template, func)
    nslots = tsize // INSTR_BYTES

    varying_slots = []
    for slot in range(nslots):
        off = toff + slot * INSTR_BYTES + IMM_BYTE
        if len({cubins[f"cal_{ci:02d}"][off] for ci in range(len(cal_vecs))}) > 1:
            varying_slots.append(off)

    # Verify ZERO byte diffs exist outside byte 9 of varying_slots
    vset = set(varying_slots)
    for ci in range(1, len(cal_vecs)):
        cb = cubins[f"cal_{ci:02d}"]
        assert len(cb) == len(template), f"cal_{ci:02d}: cubin size changed {len(cb)} != {len(template)}"
        bad = [i for i in range(len(template)) if template[i] != cb[i] and i not in vset]
        if bad:
            raise RuntimeError(f"cal_{ci:02d}: {len(bad)} diffs outside imm sites, e.g. {bad[:8]}")

    # Match each varying SASS slot to its exact (gate index, operand permutation)
    gate_sig = {}
    for gi in varying:
        for pi in range(len(_PERMS)):
            lut = _PERM_LUT[pi]
            sig = tuple(lut[cal_vecs[ci][gi]] for ci in range(len(cal_vecs)))
            gate_sig.setdefault(sig, []).append((gi, pi))

    sites = []
    unresolved = 0
    for off in varying_slots:
        sig = tuple(cubins[f"cal_{ci:02d}"][off] for ci in range(len(cal_vecs)))
        cands = gate_sig.get(sig)
        if not cands:
            unresolved += 1
            continue
        sites.append((off, cands[0][0], cands[0][1]))
    if unresolved:
        raise RuntimeError(f"{unresolved} varying SASS slots unmatched")
    n_perm = sum(1 for _, _, pi in sites if pi != 0)
    print(f"  matched {len(sites)}/{len(varying)} varying SASS sites ({n_perm} with ptxas operand permutation)", flush=True)

    # Self-check: reconstruct all calibration cubins byte-for-byte
    for ci, vec in enumerate(cal_vecs):
        buf = bytearray(template)
        for off, gi, pi in sites:
            buf[off] = _PERM_LUT[pi][vec[gi]]
        if bytes(buf) != cubins[f"cal_{ci:02d}"]:
            raise RuntimeError(f"calibration reconstruction mismatch at cal_{ci:02d}")

    print(f"  template OK: {len(sites)} patch sites, reconstructs all {len(cal_vecs)} "
          f"calibration cubins byte-for-byte in {time.perf_counter()-t0:.1f}s", flush=True)
    tpl = Des1Template(template, func, L, layout, toff, sites, hplan, cplan,
                       n_hot, assembled, set_hash)
    tpl.fast = FastPatchTable.build(tpl)
    return tpl


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_template(a):
    work = ROOT / a.out / "_build"
    tpl = build_template(a.assembled, a.depth, a.n_calib, work)
    tpl.save(ROOT / a.out)
    shutil.rmtree(work, ignore_errors=True)
    print(f"saved template -> {a.out}")


def cmd_build_rt(a):
    circuits, _ = load_circuits(a.assembled)
    src, n_hot, n_cold = des1_match_rt_source(circuits, a.depth)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    cubins, logs = _compile_cu_batch({"rt": src}, out / "_build")
    (out / "des1_rt.cubin").write_bytes(cubins["rt"])
    (out / "meta.json").write_text(json.dumps({
        "L": a.depth, "func": "des1_match_rt", "layout": key_layout(a.depth),
        "n_hot_lop3": n_hot, "n_cold_lop3": n_cold,
    }, indent=1))
    for line in logs["rt"].splitlines():
        if "Used " in line or "spill" in line or "cmem" in line:
            print(f"  ptxas: {line.strip()}")
    shutil.rmtree(out / "_build", ignore_errors=True)
    print(f"saved runtime-offset DES1 (hot={n_hot}, cold={n_cold} LOP3) -> {a.out}")


def cmd_verify_bytes(a):
    tpl = Des1Template.load(ROOT / a.template)
    rng = random.Random(777)
    cases = [(rng.getrandbits(56), rng.getrandbits(32)) for _ in range(a.n)]
    sources = {}
    for i, (b, tr) in enumerate(cases):
        h, c, _, _ = build_des1_raw(tpl._circuits, tpl.layout, b, tr)
        ho, co = apply_opt_plan(h, tpl.hplan), apply_opt_plan(c, tpl.cplan)
        sources[f"v_{i:02d}"] = des1_match_source(ho, co, tpl.layout, tpl.func)
    work = ROOT / a.template / "_verify"
    cubins, _ = _compile_cu_batch(sources, work)
    exact = 0
    for i, (b, tr) in enumerate(cases):
        patched = tpl.patch(b, tr)
        fresh = cubins[f"v_{i:02d}"]
        if patched == fresh:
            exact += 1
        else:
            print(f"  case {i} (base={b:#016x}): size patched={len(patched)} fresh={len(fresh)} "
                  f"(expected if ptxas folded a degenerate R2 cofactor)")
    shutil.rmtree(work, ignore_errors=True)
    print(f"verify-bytes: {exact}/{a.n} held-out random slabs byte-identical to fresh nvcc")


def _bits_to_u32(bits: list[int]) -> int:
    v = 0
    for d, b in enumerate(bits):
        if b:
            v |= 1 << (31 - d)
    return v


def cmd_gpu_bundle(a):
    """Build a self-contained GPU verification + benchmark bundle."""
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    tpl24 = Des1Template.load(ROOT / a.tpl24)
    tpl20 = Des1Template.load(ROOT / a.tpl20)
    rt24_cubin = (ROOT / a.rt24 / "des1_rt.cubin").read_bytes()
    (out / "des1_rt_L24.cubin").write_bytes(rt24_cubin)

    rng = random.Random(20261129)
    verify_cases = []
    fresh_sources = {}

    # 3 planted L24 slabs (including CSE-colliding 0x7218d0ec35bea1 and 0x5a5a5a5a5a5a5a)
    l24_bases = [0x5a5a5a5a5a5a5a, 0x7218d0ec35bea1, 0xd4d4954513e9a4]
    for idx, b in enumerate(l24_bases):
        sec = rng.randrange(1 << 24)
        lane = rng.randrange(32)
        k56 = key_from_coords(tpl24.layout, b, sec, lane)
        ref_b = desnet.reference([0] * 64, [(k56 >> q) & 1 for q in range(56)], salt=0, rounds=16)
        tgt_r15 = _bits_to_u32(ref_b[:32])
        tgt_r16 = _bits_to_u32(ref_b[32:])
        pname = f"v_L24_{idx}_patched.cubin"
        (out / pname).write_bytes(tpl24.patch(b, tgt_r15))
        fname = None
        if idx < 2:  # fresh-compile 1 clean + 1 CSE-colliding slab for cross-check
            fname = f"v_L24_{idx}_fresh.cubin"
            h, c, _, _ = build_des1_raw(tpl24._circuits, tpl24.layout, b, tgt_r15)
            ho, co = apply_opt_plan(h, tpl24.hplan), apply_opt_plan(c, tpl24.cplan)
            fresh_sources[f"v_L24_{idx}_fresh"] = des1_match_source(ho, co, tpl24.layout, tpl24.func)
        verify_cases.append({
            "name": f"L24_case{idx}", "L": 24, "func": tpl24.func,
            "base": b, "target_r15": tgt_r15, "target_r16": tgt_r16,
            "planted_key56": k56, "planted_section": sec, "planted_lane": lane,
            "patched": pname, "fresh": fname, "rt": "des1_rt_L24.cubin",
        })

    # 3 planted L20 slabs (including CSE-colliding 0x7218d0ec35bea1)
    l20_bases = [0x5a5a5a5a5a5a5a, 0x7218d0ec35bea1, 0x99fb6e63bc45c1]
    for idx, b in enumerate(l20_bases):
        sec = rng.randrange(1 << 20)
        lane = rng.randrange(32)
        k56 = key_from_coords(tpl20.layout, b, sec, lane)
        ref_b = desnet.reference([0] * 64, [(k56 >> q) & 1 for q in range(56)], salt=0, rounds=16)
        tgt_r15 = _bits_to_u32(ref_b[:32])
        tgt_r16 = _bits_to_u32(ref_b[32:])
        pname = f"v_L20_{idx}_patched.cubin"
        (out / pname).write_bytes(tpl20.patch(b, tgt_r15))
        fname = None
        if idx < 2:
            fname = f"v_L20_{idx}_fresh.cubin"
            h, c, _, _ = build_des1_raw(tpl20._circuits, tpl20.layout, b, tgt_r15)
            ho, co = apply_opt_plan(h, tpl20.hplan), apply_opt_plan(c, tpl20.cplan)
            fresh_sources[f"v_L20_{idx}_fresh"] = des1_match_source(ho, co, tpl20.layout, tpl20.func)
        verify_cases.append({
            "name": f"L20_case{idx}", "L": 20, "func": tpl20.func,
            "base": b, "target_r15": tgt_r15, "target_r16": tgt_r16,
            "planted_key56": k56, "planted_section": sec, "planted_lane": lane,
            "patched": pname, "fresh": fname, "rt": None,
        })

    if fresh_sources:
        fcubins, _ = _compile_cu_batch(fresh_sources, out / "_fresh")
        for tag, cb in fcubins.items():
            (out / f"{tag}.cubin").write_bytes(cb)
        shutil.rmtree(out / "_fresh", ignore_errors=True)

    # Benchmark slabs (4 distinct patched cubins per depth to rotate during turnover)
    bench_cases = []
    bench_tgt = 0xDEADBEEF
    bench_cases.append({
        "name": "des1_rt_L24", "L": 24, "func": "des1_match_rt", "is_rt": True,
        "cubins": ["des1_rt_L24.cubin"], "base": 0x123456789abcde, "target_r15": bench_tgt,
        "blocks": [64, 128], "reps": 8, "sustain_s": 8.0,
    })
    for label, tpl, reps in [("des1_patch_L24", tpl24, 8), ("des1_patch_L20", tpl20, 16)]:
        cnames = []
        for i in range(4):
            b = rng.getrandbits(56)
            cn = f"b_{label}_{i}.cubin"
            (out / cn).write_bytes(tpl.patch(b, bench_tgt))
            cnames.append(cn)
        bench_cases.append({
            "name": label, "L": tpl.L, "func": tpl.func, "is_rt": False,
            "cubins": cnames, "blocks": [64, 128, 256], "reps": reps, "sustain_s": 8.0,
        })

    # Also measure host patching speed (pure Python apply_opt_plan)
    t_p0 = time.perf_counter()
    for i in range(10):
        tpl24.patch(rng.getrandbits(56), bench_tgt)
    host_patch_ms = (time.perf_counter() - t_p0) / 10 * 1e3

    (out / "manifest.json").write_text(json.dumps({
        "verify": verify_cases, "bench": bench_cases,
        "host_patch_ms_L24": host_patch_ms,
    }, indent=1))
    shutil.copy(ROOT / "scripts/des1_match_bench.py", out / "des1_match_bench.py")
    print(f"wrote GPU bundle ({len(verify_cases)} verify, {len(bench_cases)} bench, "
          f"host_patch={host_patch_ms:.2f} ms/slab) -> {a.out}")


def cmd_verify_results(a):
    """Verify every GPU-reported R15 hit against Python DES reference."""
    manifest = json.loads((ROOT / a.bundle / "manifest.json").read_text())
    report = json.loads((ROOT / a.results).read_text())
    by_name = {tc["name"]: tc for tc in manifest["verify"]}
    assert by_name, "manifest has no verification cases!"
    reported_names = [rec["name"] for rec in report["verify"]]
    assert len(reported_names) == len(set(reported_names)), "duplicate case names in report!"
    assert set(reported_names) == set(by_name), (
        f"verify case mismatch: missing={sorted(set(by_name) - set(reported_names))}, "
        f"unexpected={sorted(set(reported_names) - set(by_name))}"
    )
    layouts = {20: key_layout(20), 24: key_layout(24)}
    ok_cases = 0
    for rec in report["verify"]:
        tc = by_name[rec["name"]]
        layout = layouts[tc["L"]]
        assert rec["found_planted"], f"{rec['name']}: planted key NOT found!"
        if rec["fresh_match"] is not None:
            assert rec["fresh_match"], f"{rec['name']}: patched != fresh hits!"
        if rec["rt_match"] is not None:
            assert rec["rt_match"], f"{rec['name']}: patched != rt hits!"
        full_matches = []
        for sec, lane in rec["hits"]:
            k56 = key_from_coords(layout, tc["base"], sec, lane)
            ref_b = desnet.reference([0] * 64, [(k56 >> q) & 1 for q in range(56)], salt=0, rounds=16)
            r15 = _bits_to_u32(ref_b[:32])
            r16 = _bits_to_u32(ref_b[32:])
            assert r15 == tc["target_r15"], f"{rec['name']}: spurious hit ({sec},{lane}) r15={r15:#x} != {tc['target_r15']:#x}"
            if r16 == tc["target_r16"]:
                full_matches.append((sec, lane, k56))
        assert (tc["planted_section"], tc["planted_lane"], tc["planted_key56"]) in full_matches
        ok_cases += 1
        print(f"  OK {rec['name']}: {len(rec['hits'])} R15 hits all exact, "
              f"full 64-bit matches={len(full_matches)} (planted key recovered!), "
              f"fresh_match={rec['fresh_match']}, rt_match={rec['rt_match']}")
    print(f"ALL {ok_cases}/{len(report['verify'])} GPU verification cases PASSED 100%!")


def cmd_bench_patch(a):
    tpl = Des1Template.load(ROOT / a.template)
    buf = bytearray(tpl.cubin)
    rng = random.Random(99)
    bases = [rng.getrandbits(56) for _ in range(a.n)]
    tgt = 0xDEADBEEF
    t0 = time.perf_counter()
    for b in bases:
        tpl.patch_into(buf, b, tgt)
    dt = (time.perf_counter() - t0) / len(bases) * 1e3
    print(f"L{tpl.L} patch_into ({'fast' if tpl.fast else 'slow'}): "
          f"{dt:.3f} ms/slab ({1000.0 / dt:.0f} slabs/s/core)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template")
    t.add_argument("--depth", type=int, required=True, choices=(20, 24))
    t.add_argument("--out", required=True)
    t.add_argument("--assembled", default=DEFAULT_ASSEMBLED)
    t.add_argument("--n-calib", type=int, default=12)
    t.set_defaults(fn=cmd_template)

    r = sub.add_parser("build-rt")
    r.add_argument("--depth", type=int, required=True, choices=(20, 24))
    r.add_argument("--out", required=True)
    r.add_argument("--assembled", default=DEFAULT_ASSEMBLED)
    r.set_defaults(fn=cmd_build_rt)

    v = sub.add_parser("verify-bytes")
    v.add_argument("--template", required=True)
    v.add_argument("--n", type=int, default=8)
    v.set_defaults(fn=cmd_verify_bytes)

    g = sub.add_parser("gpu-bundle")
    g.add_argument("--tpl24", required=True)
    g.add_argument("--tpl20", required=True)
    g.add_argument("--rt24", required=True)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_gpu_bundle)

    vr = sub.add_parser("verify-results")
    vr.add_argument("--bundle", required=True)
    vr.add_argument("--results", required=True)
    vr.set_defaults(fn=cmd_verify_results)

    bp = sub.add_parser("bench-patch")
    bp.add_argument("--template", required=True)
    bp.add_argument("--n", type=int, default=1000)
    bp.set_defaults(fn=cmd_bench_patch)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
