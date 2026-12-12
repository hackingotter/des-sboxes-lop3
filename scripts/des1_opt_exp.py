# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Experimental DES1 in-register-match optimizations & SASS patcher.

Tests three levers on top of scripts/des1_match_patch.py (3464 S-box set):
  1. 2-stage Round-15 warp early-exit:
       3 cheapest S-boxes (12 bits, 77.9% warps exit) -> __any_sync ->
       1 S-box (4 bits, 98.4% exited) -> __any_sync -> 4 cold S-boxes.
  2. Per-thread hoisted loop over Round-1-unused key bits:
       - L24 loop8:  8x loop over (18, 25, 38) -> hoists 100% R1 + 6/8 R2 + key-gen
       - L24 loop16: 4x4 nested loop over (18, 25) x (38, 54) -> hoists 100% R1 + 5/8 R2 + outer R2:S1 + key-gen
       - L20 loop16: 4x4 nested loop over (18, 25) x (35, 54) -> hoists 100% R1 + 6/8 R2 + outer R2:S1 + key-gen
  3. Multi-entry patched cubin bank for L20 (8 or 16 distinct slabs per cuModuleLoadData).

All variants keep a 100% slab-invariant DAG topology and calibrate cleanly for
byte-9 SASS immediate-patching (verified on sm_75, sm_89 and sm_120; select the
target with `build --arch`).
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import shutil
import subprocess
import sys
import time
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
import des1_match_patch as dm  # noqa: E402


# --------------------------------------------------------------------------
# Key layouts for looped variants (loop bits are always subsets of sec bits)
# --------------------------------------------------------------------------
def opt_layout(L: int, outer_bits: tuple[int, ...] = (), inner_bits: tuple[int, ...] = ()) -> dict:
    """Partition 0..55 into fixed (51-L), lane (5), outer, inner, tid_sec."""
    base_lay = dm.key_layout(L)
    fixed = base_lay["fixed"]
    fixed_set = set(fixed)
    loop_all = list(outer_bits) + list(inner_bits)
    assert len(set(loop_all)) == len(loop_all)
    assert not (set(loop_all) & fixed_set), f"loop bits intersect fixed: {set(loop_all) & fixed_set}"
    rem = [q for q in range(56) if q not in fixed_set and q not in set(loop_all)]
    lane = rem[:5]
    tid_sec = rem[5:]
    assert len(fixed) + len(lane) + len(loop_all) + len(tid_sec) == 56
    return {
        "L": L, "fixed": fixed, "lane": lane,
        "outer": list(outer_bits), "inner": list(inner_bits),
        "tid_sec": tid_sec,
        # sec = inner + outer + tid_sec so section = (tid << n_loop) | (oi << n_inner) | ii
        "sec": list(inner_bits) + list(outer_bits) + tid_sec,
    }


def pick_r15_stages(circuits: list[Circuit], fixed_set: set[int], two_stage: bool):
    """Return list of S-box groups for Round 15:
      two_stage=False -> [hot4, cold4]
      two_stage=True  -> [hot3, mid1, cold4]
    """
    scored = []
    for s in range(8):
        uk = sum(desnet.round_key_index(14, s * 6 + j) not in fixed_set for j in range(6))
        scored.append((len(circuits[s].nodes) + uk, len(circuits[s].nodes), s))
    scored.sort()
    ordered = [x[2] for x in scored]
    if not two_stage:
        return [sorted(ordered[:4]), sorted(ordered[4:])]
    return [sorted(ordered[:3]), [ordered[3]], sorted(ordered[4:])]


# --------------------------------------------------------------------------
# Staged netlist builder (supports pre / outer / inner_hot / mid1 / cold4)
# --------------------------------------------------------------------------
def _eval_sbox_generic(net, circuits, B, K, rnd, s):
    src = 32 if rnd % 2 == 0 else 0
    in_refs = [dm._xor_refs(net, B[src + desnet.E[s * 6 + j] - 1],
                            K[desnet.round_key_index(rnd, s * 6 + j)], f"r{rnd+1}:key")
               for j in range(6)]
    const_vals = {j: r[1] for j, r in enumerate(in_refs) if r[0] == "c"}
    dyn = [(j, r[1], r[2]) for j, r in enumerate(in_refs) if r[0] == "n"]
    nc = len(const_vals)
    tag = f"r{rnd+1}:sbox"
    if nc == 6:
        x = sum(const_vals[j] << (5 - j) for j in range(6))
        y = sbox_lookup(s, x)
        return [("c", (y >> (3 - k)) & 1) for k in range(4)]
    if nc in (3, 4, 5):
        slots, vids, pols = [d[0] for d in dyn], [d[1] for d in dyn], [d[2] for d in dyn]
        leaves = vids + [vids[0]] * (3 - len(vids))
        return [("n", net.add(leaves[0], leaves[1], leaves[2],
                              dm._eval_sbox_lut3(s, k, const_vals, slots, pols), tag), 0)
                for k in range(4)]
    if nc == 2:
        slots, vids, pols = [d[0] for d in dyn], [d[1] for d in dyn], [d[2] for d in dyn]
        assert len(set(vids)) == 4
        outs = []
        for k in range(4):
            imm0, imm1 = dm._eval_sbox_lut4_split(s, k, const_vals, slots, pols)
            lo = net.add(vids[1], vids[2], vids[3], imm0, tag)
            hi = net.add(vids[1], vids[2], vids[3], imm1, tag)
            outs.append(("n", net.add(vids[0], hi, lo, 0xCA, tag), 0))
        return outs
    assert nc == 0, f"unexpected nc={nc} at r{rnd+1} s{s}"
    return dm._emit_circuit_with_pols(net, circuits[s], in_refs, tag)


def build_staged_raw(circuits: list[Circuit], layout: dict, base: int,
                     target_r15: int, two_stage: bool) -> dict:
    """Build slab-invariant multi-stage raw netlists:
      - pre:   Round 1 (100% invariant of loop bits) + loop-invariant Round-2 S-boxes
      - outer: Round-2 S-boxes depending on outer_bits only (empty if no outer loop)
      - body:  remaining Round-2 S-boxes + Rounds 3..14 + Round-15 stage 0 (hot3 or hot4)
      - mid:   Round-15 stage 1 (mid1, only when two_stage=True)
      - cold:  Round-15 final stage (cold4)

    When outer == inner == [], pre and outer are empty and everything stays in
    `body` so lutmap optimizes Rounds 1..15 together (identical to des1_match_patch).
    """
    fixed_set = set(layout["fixed"])
    outer_set = set(layout["outer"])
    inner_set = set(layout["inner"])
    loop_set = outer_set | inner_set
    has_loop = bool(loop_set)
    tb = [(target_r15 >> (31 - d)) & 1 for d in range(32)]
    stages_r15 = pick_r15_stages(circuits, fixed_set, two_stage)

    K = [("c", (base >> q) & 1) if q in fixed_set else ("n", desnet.NB + q, 0) for q in range(56)]
    B = [("c", 0) for _ in range(64)]

    # Classify Round-2 S-boxes by whether they depend on inner_set / outer_set
    if has_loop:
        # Verify Round 1 does NOT touch any loop bit
        r1_keys = {desnet.round_key_index(0, j) for j in range(48)}
        assert not (r1_keys & loop_set), f"loop bits used in R1: {r1_keys & loop_set}"
        r2_sbox_keys = [{desnet.round_key_index(1, s * 6 + j) for j in range(6)} for s in range(8)]
        r2_pre = [s for s in range(8) if not (r2_sbox_keys[s] & loop_set)]
        r2_outer = [s for s in range(8) if (r2_sbox_keys[s] & outer_set) and not (r2_sbox_keys[s] & inner_set)]
        r2_inner = [s for s in range(8) if s not in r2_pre and s not in r2_outer]
    else:
        r2_pre, r2_outer, r2_inner = [], [], list(range(8))

    # --- Stage: PRE (if has_loop) ---
    pre_net = desnet.Netlist()
    pre_map = {}   # state slot idx (0..63) -> leaf id in downstream netlist
    pre_pols = {}  # state slot idx (0..63) -> polarity carried into downstream
    next_leaf = 0  # leaves 0..63 in downstream stages represent exported state bits!

    if has_loop:
        # Round 1
        upd = {}
        for s in range(8):
            outs = _eval_sbox_generic(pre_net, circuits, B, K, 0, s)
            for k in range(4):
                d = 0 + desnet.P_INV[s * 4 + k]
                upd[d] = dm._xor_refs(pre_net, B[d], outs[k], "r1:acc")
        for d, r in upd.items():
            B[d] = r
        # Invariant Round-2 S-boxes (dst = 32..63)
        for s in r2_pre:
            outs = _eval_sbox_generic(pre_net, circuits, B, K, 1, s)
            for k in range(4):
                d = 32 + desnet.P_INV[s * 4 + k]
                B[d] = dm._xor_refs(pre_net, B[d], outs[k], "r2:acc")

        # Export all dynamic bits of B[0..31] (R1) and computed B[32..63] (R2_pre)
        pre_out_slots = [i for i in range(64) if B[i][0] == "n"]
        assert len(pre_out_slots) <= 64
        pre_net.outputs = [B[i][1] for i in pre_out_slots]
        for slot in pre_out_slots:
            pre_map[slot] = next_leaf
            pre_pols[slot] = B[slot][2]
            B[slot] = ("n", next_leaf, B[slot][2])
            next_leaf += 1
    else:
        pre_out_slots = []

    # --- Stage: OUTER (if outer_set and r2_outer) ---
    outer_net = desnet.Netlist()
    outer_out_slots = []
    if has_loop and r2_outer:
        for s in r2_outer:
            outs = _eval_sbox_generic(outer_net, circuits, B, K, 1, s)
            for k in range(4):
                d = 32 + desnet.P_INV[s * 4 + k]
                B[d] = dm._xor_refs(outer_net, B[d], outs[k], "r2o:acc")
        outer_out_slots = [32 + desnet.P_INV[s * 4 + k] for s in r2_outer for k in range(4)]
        assert all(B[d][0] == "n" for d in outer_out_slots)
        outer_net.outputs = [B[d][1] for d in outer_out_slots]
        for slot in outer_out_slots:
            assert next_leaf < 64
            B[slot] = ("n", next_leaf, B[slot][2])
            next_leaf += 1

    # --- Stage: BODY (remaining R1/R2 + Rounds 3..14 + R15 stage 0) ---
    body_net = desnet.Netlist()
    if not has_loop:
        # Round 1
        upd = {}
        for s in range(8):
            outs = _eval_sbox_generic(body_net, circuits, B, K, 0, s)
            for k in range(4):
                d = desnet.P_INV[s * 4 + k]
                upd[d] = dm._xor_refs(body_net, B[d], outs[k], "r1:acc")
        for d, r in upd.items():
            B[d] = r
    # Remaining Round-2 S-boxes
    for s in r2_inner:
        outs = _eval_sbox_generic(body_net, circuits, B, K, 1, s)
        for k in range(4):
            d = 32 + desnet.P_INV[s * 4 + k]
            B[d] = dm._xor_refs(body_net, B[d], outs[k], "r2i:acc")

    # Rounds 3..14 (rnd = 2..13)
    for rnd in range(2, 14):
        dst = 0 if rnd % 2 == 0 else 32
        upd = {}
        for s in range(8):
            outs = _eval_sbox_generic(body_net, circuits, B, K, rnd, s)
            for k in range(4):
                d = dst + desnet.P_INV[s * 4 + k]
                upd[d] = dm._xor_refs(body_net, B[d], outs[k], f"r{rnd+1}:acc")
        for d, r in upd.items():
            B[d] = r

    # Round 15 stage 0 (hot3 or hot4)
    alive = None
    for s in stages_r15[0]:
        outs = _eval_sbox_generic(body_net, circuits, B, K, 14, s)
        for k in range(4):
            d = desnet.P_INV[s * 4 + k]
            br, or_ = B[d], outs[k]
            want = br[2] ^ or_[2] ^ tb[d]
            if alive is None:
                alive = body_net.add(br[1], or_[1], or_[1], 0xC3 if want == 0 else 0x3C, "r15:chk")
            else:
                alive = body_net.add(alive, br[1], or_[1], 0x90 if want == 0 else 0x60, "r15:chk")

    # Downstream R15 stages need R14 bits read by remaining S-boxes + L14 dst bits for remaining S-boxes
    rem_sboxes = [s for grp in stages_r15[1:] for s in grp]
    rem_r14_idxs = sorted({desnet.E[s * 6 + j] - 1 for s in rem_sboxes for j in range(6)})
    rem_l14_dsts = [desnet.P_INV[s * 4 + k] for s in rem_sboxes for k in range(4)]
    body_exports = [("n", alive, 0)] + [B[32 + i] for i in rem_r14_idxs] + [B[d] for d in rem_l14_dsts]
    assert len(body_exports) <= 64
    body_net.outputs = [r[1] for r in body_exports]
    body_exp_pols = [r[2] for r in body_exports]

    # Build downstream R15 stages (leaves: 0=alive, 1..n_r14=R14, next=L14, 64..119=K)
    stage_B = [None] * 64
    for pos, r14_i in enumerate(rem_r14_idxs):
        stage_B[32 + r14_i] = ("n", 1 + pos, body_exp_pols[1 + pos])
    off_l14 = 1 + len(rem_r14_idxs)
    for pos, d in enumerate(rem_l14_dsts):
        stage_B[d] = ("n", off_l14 + pos, body_exp_pols[off_l14 + pos])

    tail_nets = []
    for st_idx, grp in enumerate(stages_r15[1:], start=1):
        tnet = desnet.Netlist()
        c_alive = 0  # leaf 0 = incoming alive
        for s in grp:
            in_refs = [dm._xor_refs(tnet, stage_B[32 + desnet.E[s * 6 + j] - 1],
                                    K[desnet.round_key_index(14, s * 6 + j)], f"r15s{st_idx}:key")
                       for j in range(6)]
            outs = dm._emit_circuit_with_pols(tnet, circuits[s], in_refs, f"r15s{st_idx}:sbox")
            for k in range(4):
                d = desnet.P_INV[s * 4 + k]
                br, or_ = stage_B[d], outs[k]
                want = br[2] ^ or_[2] ^ tb[d]
                c_alive = tnet.add(c_alive, br[1], or_[1], 0x90 if want == 0 else 0x60, f"r15s{st_idx}:chk")
        tnet.outputs = [c_alive]
        tail_nets.append(tnet)

    return {
        "pre": pre_net, "outer": outer_net, "body": body_net, "tails": tail_nets,
        "pre_out_slots": pre_out_slots, "outer_out_slots": outer_out_slots,
        "rem_r14_idxs": rem_r14_idxs, "rem_l14_dsts": rem_l14_dsts,
        "stages_r15": stages_r15, "r2_pre": r2_pre, "r2_outer": r2_outer, "r2_inner": r2_inner,
    }


def make_staged_plans(raw: dict) -> dict:
    plans = {}
    for name in ("pre", "outer", "body"):
        net = raw[name]
        plans[name] = dm.make_opt_plan(net) if net.gates else None
    plans["tails"] = [dm.make_opt_plan(t) for t in raw["tails"]]
    return plans


def apply_staged_plans(raw: dict, plans: dict) -> dict:
    out = dict(raw)
    for name in ("pre", "outer", "body"):
        out[name] = dm.apply_opt_plan(raw[name], plans[name]) if plans[name] is not None else raw[name]
    out["tails"] = [dm.apply_opt_plan(t, p) for t, p in zip(raw["tails"], plans["tails"])]
    return out


def combined_imms(opt: dict) -> list[int]:
    iv = []
    for name in ("pre", "outer", "body"):
        iv.extend(g[3] for g in opt[name].gates)
    for t in opt["tails"]:
        iv.extend(g[3] for g in t.gates)
    return iv


def combined_gates(opt: dict) -> list[tuple[int, int, int, int, int]]:
    """List of (part_id, a, b, c, imm) matching combined_imms order."""
    res = []
    pid = 0
    for name in ("pre", "outer", "body"):
        for a, b, c, imm in opt[name].gates:
            res.append((pid, a, b, c, imm))
        pid += 1
    for t in opt["tails"]:
        for a, b, c, imm in t.gates:
            res.append((pid, a, b, c, imm))
        pid += 1
    return res


def replace_combined_imms(opt: dict, vec: list[int]) -> dict:
    out = dict(opt)
    pos = 0
    for name in ("pre", "outer", "body"):
        net = opt[name]
        ng = len(net.gates)
        out[name] = desnet.Netlist(
            gates=[(a, b, c, vec[pos + i]) for i, (a, b, c, _) in enumerate(net.gates)],
            outputs=list(net.outputs), tag=list(net.tag))
        pos += ng
    ntails = []
    for t in opt["tails"]:
        ng = len(t.gates)
        ntails.append(desnet.Netlist(
            gates=[(a, b, c, vec[pos + i]) for i, (a, b, c, _) in enumerate(t.gates)],
            outputs=list(t.outputs), tag=list(t.tag)))
        pos += ng
    out["tails"] = ntails
    assert pos == len(vec)
    return out


# --------------------------------------------------------------------------
# CUDA source emitter for staged/looped/2-stage kernel
# --------------------------------------------------------------------------
def emit_staged_cuda(opt: dict, layout: dict, func: str = "des1_opt",
                     include_header: bool = True,
                     recompute_tid_keys: bool = False) -> str:
    L_leaves = desnet.NB + desnet.NK
    lane_map = {q: i for i, q in enumerate(layout["lane"])}
    outer_map = {q: i for i, q in enumerate(layout["outer"])}
    inner_map = {q: i for i, q in enumerate(layout["inner"])}
    tid_map = {q: i for i, q in enumerate(layout["tid_sec"])}

    n_pre_out = len(opt["pre_out_slots"])
    n_outer_out = len(opt["outer_out_slots"])
    n_r14 = len(opt["rem_r14_idxs"])
    n_l14 = len(opt["rem_l14_dsts"])
    has_outer = bool(layout["outer"])
    has_inner = bool(layout["inner"])
    has_loop = has_outer or has_inner

    def kname(q):
        return f"K{q}"

    def pre_ref(x):
        if desnet.NB <= x < L_leaves:
            return kname(x - desnet.NB)
        return f"p{x - L_leaves}"

    def outer_ref(x):
        if x < n_pre_out:
            return f"po_{x}"
        if desnet.NB <= x < L_leaves:
            return kname(x - desnet.NB)
        return f"o{x - L_leaves}"

    def body_ref(x):
        if x < n_pre_out:
            return f"po_{x}"
        if x < n_pre_out + n_outer_out:
            return f"oo_{x - n_pre_out}"
        if desnet.NB <= x < L_leaves:
            return kname(x - desnet.NB)
        return f"b{x - L_leaves}"

    def tail_ref(ti, x):
        if x == 0:
            return "alive"
        if 1 <= x <= n_r14:
            return f"r14_{x - 1}"
        if n_r14 + 1 <= x <= n_r14 + n_l14:
            return f"l14_{x - (n_r14 + 1)}"
        if desnet.NB <= x < L_leaves:
            return kname(x - desnet.NB)
        return f"t{ti}_{x - L_leaves}"

    def used_keys_in(net):
        return {x - desnet.NB for g in net.gates for x in g[:3] if desnet.NB <= x < L_leaves}

    all_used_k = (used_keys_in(opt["pre"]) | used_keys_in(opt["outer"]) |
                  used_keys_in(opt["body"]))
    for t in opt["tails"]:
        all_used_k |= used_keys_in(t)

    lines = []
    if include_header:
        lines.append(MISC_H)
    lines.append(f"__kernel void {func}(uint *hit_count, uint *hits, uint max_hits)")
    lines.append("{")
    lines.append("\tuint tid = (uint)blockIdx.x * (uint)blockDim.x + (uint)threadIdx.x;")

    # Define lane constants and (if not recomputing inside loop) tid_sec keys
    for q in sorted(all_used_k):
        if q in lane_map:
            lines.append(f"\tconst vtype K{q} = 0x{LANE[lane_map[q]]:08x}u;")
        elif q in tid_map and not recompute_tid_keys:
            sh = tid_map[q]
            expr = "tid & 1u" if sh == 0 else f"(tid >> {sh}) & 1u"
            lines.append(f"\tconst vtype K{q} = -(vtype)({expr});")

    # PRE stage
    if opt["pre"].gates:
        if recompute_tid_keys:
            for q in sorted(used_keys_in(opt["pre"])):
                if q in tid_map:
                    sh = tid_map[q]
                    expr = "tid & 1u" if sh == 0 else f"(tid >> {sh}) & 1u"
                    lines.append(f"\tconst vtype K{q} = -(vtype)({expr});")
        for i, (a, b, c, imm) in enumerate(opt["pre"].gates):
            lines.append(f"\tvtype p{i} = lut3({pre_ref(a)}, {pre_ref(b)}, {pre_ref(c)}, 0x{imm:02x});")
        for i, o in enumerate(opt["pre"].outputs):
            lines.append(f"\tvtype po_{i} = {pre_ref(o)};")

    ind = "\t"
    # OUTER loop
    if has_outer:
        n_out = 1 << len(layout["outer"])
        lines.append(f"{ind}#pragma unroll 1")
        lines.append(f"{ind}for (uint oi = 0u; oi < {n_out}u; ++oi) {{")
        ind += "\t"
        for q, sh in sorted(outer_map.items(), key=lambda kv: kv[1]):
            expr = "oi & 1u" if sh == 0 else f"(oi >> {sh}) & 1u"
            lines.append(f"{ind}const vtype K{q} = -(vtype)({expr});")
        if opt["outer"].gates:
            for i, (a, b, c, imm) in enumerate(opt["outer"].gates):
                lines.append(f"{ind}vtype o{i} = lut3({outer_ref(a)}, {outer_ref(b)}, {outer_ref(c)}, 0x{imm:02x});")
            for i, o in enumerate(opt["outer"].outputs):
                lines.append(f"{ind}vtype oo_{i} = {outer_ref(o)};")

    # INNER loop
    if has_inner:
        n_in = 1 << len(layout["inner"])
        lines.append(f"{ind}#pragma unroll 1")
        lines.append(f"{ind}for (uint ii = 0u; ii < {n_in}u; ++ii) {{")
        ind += "\t"
        for q, sh in sorted(inner_map.items(), key=lambda kv: kv[1]):
            expr = "ii & 1u" if sh == 0 else f"(ii >> {sh}) & 1u"
            lines.append(f"{ind}const vtype K{q} = -(vtype)({expr});")

    if recompute_tid_keys and has_loop:
        pre_k = used_keys_in(opt["pre"])
        for q in sorted(all_used_k - pre_k):
            if q in tid_map:
                sh = tid_map[q]
                expr = "tid & 1u" if sh == 0 else f"(tid >> {sh}) & 1u"
                lines.append(f"{ind}const vtype K{q} = -(vtype)({expr});")

    # BODY stage
    for i, (a, b, c, imm) in enumerate(opt["body"].gates):
        lines.append(f"{ind}vtype b{i} = lut3({body_ref(a)}, {body_ref(b)}, {body_ref(c)}, 0x{imm:02x});")
    lines.append(f"{ind}vtype alive = {body_ref(opt['body'].outputs[0])};")
    for i in range(n_r14):
        lines.append(f"{ind}vtype r14_{i} = {body_ref(opt['body'].outputs[1 + i])};")
    for i in range(n_l14):
        lines.append(f"{ind}vtype l14_{i} = {body_ref(opt['body'].outputs[1 + n_r14 + i])};")

    # Nested warp-ballot tail stages!
    t_ind = ind
    for ti, tnet in enumerate(opt["tails"]):
        lines.append(f"{t_ind}if (__any_sync(0xffffffffu, alive)) {{")
        t_ind += "\t"
        for i, (a, b, c, imm) in enumerate(tnet.gates):
            lines.append(f"{t_ind}vtype t{ti}_{i} = lut3({tail_ref(ti, a)}, {tail_ref(ti, b)}, {tail_ref(ti, c)}, 0x{imm:02x});")
        lines.append(f"{t_ind}alive = {tail_ref(ti, tnet.outputs[0])};")

    # Final hit write (inside innermost ballot)
    n_in_bits = len(layout["inner"])
    n_out_bits = len(layout["outer"])
    if has_outer and has_inner:
        sec_expr = f"((tid << {n_in_bits + n_out_bits}u) | (oi << {n_in_bits}u) | ii)"
    elif has_inner:
        sec_expr = f"((tid << {n_in_bits}u) | ii)"
    elif has_outer:
        sec_expr = f"((tid << {n_out_bits}u) | oi)"
    else:
        sec_expr = "tid"

    lines.append(f"{t_ind}if (alive) {{")
    lines.append(f"{t_ind}\tuint idx = atomicAdd(hit_count, 1u);")
    lines.append(f"{t_ind}\tif (idx < max_hits) {{")
    lines.append(f"{t_ind}\t\thits[idx * 2u] = {sec_expr};")
    lines.append(f"{t_ind}\t\thits[idx * 2u + 1u] = alive;")
    lines.append(f"{t_ind}\t}}")
    lines.append(f"{t_ind}}}")

    for _ in opt["tails"]:
        t_ind = t_ind[:-1]
        lines.append(f"{t_ind}}}")

    if has_inner:
        ind = ind[:-1]
        lines.append(f"{ind}}}")
    if has_outer:
        ind = ind[:-1]
        lines.append(f"{ind}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Template calibration for any variant (including multi-entry banks!)
# --------------------------------------------------------------------------
def calibrate_variant(name: str, L: int, outer_bits: tuple[int, ...], inner_bits: tuple[int, ...],
                      two_stage: bool, n_entries: int = 1, maxrreg: int = 0,
                      recompute_tid_keys: bool = False, n_calib: int = 12,
                      workdir: Path = ROOT / "build/_exp_cal", arch: str = ARCH) -> dict:
    circuits, _ = dm.load_circuits()
    layout = opt_layout(L, outer_bits, inner_bits)
    raw0 = build_staged_raw(circuits, layout, 0, 0, two_stage)
    plans = make_staged_plans(raw0)
    opt0 = apply_staged_plans(raw0, plans)
    gates0 = combined_gates(opt0)
    n_tot = len(gates0)

    # Probe 32 random (base, target) to find varying gates
    rng = random.Random(2026 + hash(name) % 10000)
    probes = []
    for _ in range(32):
        r = build_staged_raw(circuits, layout, rng.getrandbits(56), rng.getrandbits(32), two_stage)
        probes.append(combined_imms(apply_staged_plans(r, plans)))
    varying = [gi for gi in range(n_tot) if len({p[gi] for p in probes}) > 1]

    pools = {gi: dm._same_support_imms(gates0[gi][1], gates0[gi][2], gates0[gi][3]) for gi in varying}

    def make_nc(choose_fn):
        used = {}
        vec = []
        for gi, (pid, a, b, c, imm) in enumerate(gates0):
            key = (pid, tuple(sorted((a, b, c))))
            taken = used.setdefault(key, set())
            if gi not in pools:
                vec.append(imm)
                taken.add(imm)
            else:
                v = choose_fn(gi, imm, taken)
                vec.append(v)
                taken.add(v)
        return vec

    base_imms = make_nc(
        lambda gi, imm, taken: imm if (imm in pools[gi] and imm not in taken)
        else next(v for v in pools[gi] if v not in taken)
    )
    cal_vecs = [base_imms]
    for _ in range(n_calib):
        cal_vecs.append(make_nc(lambda gi, _imm, taken: rng.choice([v for v in pools[gi] if v not in taken])))

    # Compile calibration cubins for single entry (even if n_entries > 1, calibrate 1 entry
    # and then compile the multi-entry template with identical base_imms so each entry's
    # .text section has identical relative offsets!)
    sources = {}
    for ci, vec in enumerate(cal_vecs):
        o = replace_combined_imms(opt0, vec)
        sources[f"cal_{ci:02d}"] = emit_staged_cuda(o, layout, "des1_opt", True, recompute_tid_keys)

    if n_entries > 1:
        o0 = replace_combined_imms(opt0, base_imms)
        parts = [MISC_H]
        for ei in range(n_entries):
            parts.append(emit_staged_cuda(o0, layout, f"des1_slab_{ei:04d}", False, recompute_tid_keys))
        sources["bank"] = "\n".join(parts)

    wdir = workdir / f"{name}_{arch}"
    shutil.rmtree(wdir, ignore_errors=True)
    wdir.mkdir(parents=True, exist_ok=True)
    cmds = []
    rflag = f"-maxrregcount={maxrreg}" if maxrreg else ""
    for tag, src in sources.items():
        d = wdir / "src" / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "k.cu").write_text(src)
        cmds.append(f"(cd /work/src/{tag} && nvcc -arch={arch} -cubin -O3 {rflag} -Xptxas=-v -I. "
                    f"-o ../../{tag}.cubin k.cu > ptxas.txt 2>&1) &")
    subprocess.run(["docker", "run", "--rm", "-v", f"{wdir}:/work", IMAGE, "sh", "-c",
                    "\n".join(cmds) + "\nwait"], check=True)

    cubins = {tag: (wdir / f"{tag}.cubin").read_bytes() for tag in sources}
    log0 = (wdir / "src/cal_00/ptxas.txt").read_text()
    reg_info = [l.strip() for l in log0.splitlines() if "Used " in l or "spill" in l]

    tpl_single = cubins["cal_00"]
    toff0, tsize0 = text_section(tpl_single, "des1_opt")
    nslots = tsize0 // INSTR_BYTES

    varying_rel = []
    for slot in range(nslots):
        rel = slot * INSTR_BYTES + IMM_BYTE
        if len({cubins[f"cal_{ci:02d}"][toff0 + rel] for ci in range(len(cal_vecs))}) > 1:
            varying_rel.append(rel)

    vset = {toff0 + rel for rel in varying_rel}
    for ci in range(1, len(cal_vecs)):
        cb = cubins[f"cal_{ci:02d}"]
        assert len(cb) == len(tpl_single), f"{name} cal_{ci:02d} len mismatch"
        bad = [i for i in range(len(tpl_single)) if tpl_single[i] != cb[i] and i not in vset]
        if bad:
            raise RuntimeError(f"{name} cal_{ci:02d}: {len(bad)} diffs outside imm sites, e.g. {bad[:6]}")

    gate_sig = {}
    for gi in varying:
        for pi in range(len(dm._PERMS)):
            lut = dm._PERM_LUT[pi]
            sig = tuple(lut[cal_vecs[ci][gi]] for ci in range(len(cal_vecs)))
            gate_sig.setdefault(sig, []).append((gi, pi))

    rel_sites = []
    for rel in varying_rel:
        sig = tuple(cubins[f"cal_{ci:02d}"][toff0 + rel] for ci in range(len(cal_vecs)))
        cands = gate_sig.get(sig)
        if not cands:
            raise RuntimeError(f"{name}: unmatched SASS slot rel={rel}")
        rel_sites.append((rel, cands[0][0], cands[0][1]))

    # Verify single-entry reconstruction
    for ci, vec in enumerate(cal_vecs):
        buf = bytearray(tpl_single)
        for rel, gi, pi in rel_sites:
            buf[toff0 + rel] = dm._PERM_LUT[pi][vec[gi]]
        assert bytes(buf) == cubins[f"cal_{ci:02d}"]

    # If multi-entry bank: verify every entry's .text matches tpl_single's .text byte-for-byte!
    entry_toffs = [toff0]
    tpl_cubin = tpl_single
    funcs = ["des1_opt"]
    if n_entries > 1:
        tpl_cubin = cubins["bank"]
        funcs = [f"des1_slab_{ei:04d}" for ei in range(n_entries)]
        entry_toffs = []
        ref_text = tpl_single[toff0:toff0 + tsize0]
        for fn in funcs:
            to, ts = text_section(tpl_cubin, fn)
            assert ts == tsize0 and tpl_cubin[to:to + ts] == ref_text, f"{name}: bank entry {fn} .text differs!"
            entry_toffs.append(to)

    gcounts = {
        "pre": len(opt0["pre"].gates),
        "outer": len(opt0["outer"].gates),
        "body": len(opt0["body"].gates),
        "tails": [len(t.gates) for t in opt0["tails"]],
    }
    n_iter = (1 << (len(outer_bits) + len(inner_bits)))
    eff_hot = (gcounts["pre"] / n_iter +
               (gcounts["outer"] / (1 << len(inner_bits)) if outer_bits else 0) +
               gcounts["body"] +
               (0.221 * gcounts["tails"][0] if two_stage else 0))
    print(f"OK {name:22s} | pre={gcounts['pre']:3d} out={gcounts['outer']:2d} body={gcounts['body']:4d} "
          f"tails={gcounts['tails']} | eff_hot≈{eff_hot:6.1f} | sites={len(rel_sites):4d} | "
          f"{' ; '.join(reg_info)}", flush=True)

    shutil.rmtree(wdir, ignore_errors=True)
    return {
        "name": name, "L": L, "layout": layout, "two_stage": two_stage,
        "n_entries": n_entries, "funcs": funcs, "entry_toffs": entry_toffs,
        "rel_sites": rel_sites, "plans": plans, "tpl_cubin": tpl_cubin,
        "gcounts": gcounts, "eff_hot": eff_hot, "reg_info": reg_info, "arch": arch,
    }


def patch_variant(var: dict, cases: list[tuple[int, int]]) -> bytes:
    """Patch one or `n_entries` slabs (base, target_r15) into `var['tpl_cubin']`."""
    assert len(cases) == var["n_entries"]
    circuits, _ = dm.load_circuits()
    buf = bytearray(var["tpl_cubin"])
    for toff, (base, tgt) in zip(var["entry_toffs"], cases):
        raw = build_staged_raw(circuits, var["layout"], base, tgt, var["two_stage"])
        opt = apply_staged_plans(raw, var["plans"])
        iv = combined_imms(opt)
        for rel, gi, pi in var["rel_sites"]:
            buf[toff + rel] = dm._PERM_LUT[pi][iv[gi]]
    return bytes(buf)


def build_all_and_bundle(outdir: Path, arch: str = ARCH, only: list[str] | None = None):
    outdir.mkdir(parents=True, exist_ok=True)
    # All variants to test & benchmark on idle RTX 2080 Super:
    specs = [
        # (name, L, outer, inner, two_stage, n_entries, maxrreg, recompute_tid_keys)
        ("L24_base",          24, (),       (),       False, 1,  0,   False),
        ("L24_2stage",        24, (),       (),       True,  1,  0,   False),
        ("L24_loop8",         24, (),       (18,25,38), False, 1, 0,  False),
        ("L24_loop8_2st",     24, (),       (18,25,38), True,  1, 0,  False),
        ("L24_loop8_b4",      24, (),       (18,25,38), False, 4, 0,  False),
        ("L24_loop8_2st_b4",  24, (),       (18,25,38), True,  4, 0,  False),
        ("L24_loop8_2st_b8",  24, (),       (18,25,38), True,  8, 0,  False),
        ("L24_loop8_2st_b16", 24, (),       (18,25,38), True, 16, 0,  False),
        ("L23_loop8_2st_b8",  23, (),       (18,25,38), True,  8, 0,  False),
        ("L25_loop8_2st_b4",  25, (),       (35,43,54), True,  4, 0,  False),
        ("L24_loop8_r128",    24, (),       (18,25,38), False, 1, 128, False),
        ("L24_loop16",        24, (18,25),  (38,54),  False, 1,  0,   False),
        ("L24_loop16_r128",   24, (18,25),  (38,54),  False, 1,  128, False),
        ("L24_loop16_2st",    24, (18,25),  (38,54),  True,  1,  0,   False),
        ("L20_bank8",         20, (),       (),       False, 8,  0,   False),
        ("L20_bank8_2st",     20, (),       (),       True,  8,  0,   False),
        ("L20_loop16_bank8",  20, (18,25),  (35,54),  True,  8,  0,   False),
        ("L20_loop16_r128_b8",20, (18,25),  (35,54),  True,  8,  128, False),
    ]

    if only:
        unknown = set(only) - {sp[0] for sp in specs}
        if unknown:
            raise SystemExit(f"unknown variants: {sorted(unknown)}")
        specs = [sp for sp in specs if sp[0] in only]

    variants = {}
    for sp in specs:
        variants[sp[0]] = calibrate_variant(*sp, arch=arch)

    # Emit GPU verification + benchmark bundle!
    rng = random.Random(77777)
    verify_cases = []
    bench_cases = []
    bench_tgt = 0xDEADBEEF

    for name, var in variants.items():
        L = var["L"]
        lay = var["layout"]
        n_loop_bits = len(lay["outer"]) + len(lay["inner"])
        gws_threads = 1 << (L - n_loop_bits)
        keys_per_slab = 1 << (L + 5)

        # 1. Planted-key verification cubin (every entry in a bank gets its own planted key!)
        v_cases = []
        v_meta = []
        for ei in range(var["n_entries"]):
            b = rng.getrandbits(56)
            sec = rng.randrange(1 << L)
            lane = rng.randrange(32)
            k56 = dm.key_from_coords(lay, b, sec, lane)
            ref_b = desnet.reference([0] * 64, [(k56 >> q) & 1 for q in range(56)], salt=0, rounds=16)
            tgt_r15 = dm._bits_to_u32(ref_b[:32])
            tgt_r16 = dm._bits_to_u32(ref_b[32:])
            v_cases.append((b, tgt_r15))
            v_meta.append({
                "func": var["funcs"][ei], "base": b, "target_r15": tgt_r15,
                "target_r16": tgt_r16, "planted_key56": k56,
                "planted_section": sec, "planted_lane": lane,
            })
        vname = f"v_{name}.cubin"
        (outdir / vname).write_bytes(patch_variant(var, v_cases))
        verify_cases.append({
            "name": name, "L": L, "gws_threads": gws_threads, "cubin": vname,
            "entries": v_meta, "layout": lay,
        })

        # 2. Benchmark cubins (2 distinct patched cubins to alternate during turnover)
        b_cubins = []
        for ci in range(2):
            cases = [(rng.getrandbits(56), bench_tgt) for _ in range(var["n_entries"])]
            bn = f"b_{name}_{ci}.cubin"
            (outdir / bn).write_bytes(patch_variant(var, cases))
            b_cubins.append(bn)
        bench_cases.append({
            "name": name, "L": L, "gws_threads": gws_threads, "keys_per_slab": keys_per_slab,
            "n_entries": var["n_entries"], "funcs": var["funcs"], "cubins": b_cubins,
            "blocks": [64, 128, 256], "gcounts": var["gcounts"],
            "eff_hot": var["eff_hot"], "reg_info": var["reg_info"],
        })

    (outdir / "manifest.json").write_text(json.dumps({
        "arch": arch, "verify": verify_cases, "bench": bench_cases,
    }, indent=1))
    print(f"\nwrote {len(variants)} verified/bench variants -> {outdir}", flush=True)


def verify_results(bundle: Path, results_path: Path):
    man = json.loads((bundle / "manifest.json").read_text())
    rep = json.loads(results_path.read_text())
    by_name = {v["name"]: v for v in man["verify"]}
    assert by_name, "manifest has no verification variants!"
    reported_names = [rec["name"] for rec in rep["verify"]]
    assert len(reported_names) == len(set(reported_names)), "duplicate variant names in report!"
    assert set(reported_names) == set(by_name), (
        f"verify variant mismatch: missing={sorted(set(by_name) - set(reported_names))}, "
        f"unexpected={sorted(set(reported_names) - set(by_name))}"
    )
    ok = 0
    for rec in rep["verify"]:
        vc = by_name[rec["name"]]
        lay = vc["layout"]
        assert vc["entries"], f"{rec['name']}: manifest has no entries!"
        assert len(rec["entries"]) == len(vc["entries"]), (
            f"{rec['name']}: entry count mismatch ({len(rec['entries'])} != {len(vc['entries'])})"
        )
        for em, er in zip(vc["entries"], rec["entries"]):
            assert er.get("func", em["func"]) == em["func"], (
                f"{rec['name']}: entry func mismatch ({er.get('func')} != {em['func']})"
            )
            assert er["found_planted"], f"{rec['name']} {em['func']}: planted key NOT found!"
            full = []
            for sec, lane in er["hits"]:
                k56 = dm.key_from_coords(lay, em["base"], sec, lane)
                ref_b = desnet.reference([0] * 64, [(k56 >> q) & 1 for q in range(56)], salt=0, rounds=16)
                assert dm._bits_to_u32(ref_b[:32]) == em["target_r15"], "spurious hit!"
                if dm._bits_to_u32(ref_b[32:]) == em["target_r16"]:
                    full.append((sec, lane, k56))
            assert (em["planted_section"], em["planted_lane"], em["planted_key56"]) in full
        ok += 1
        print(f"  OK {rec['name']:22s}: {len(vc['entries'])}/{len(vc['entries'])} entries recovered exact planted keys")
    print(f"ALL {ok}/{len(rep['verify'])} variants PASSED 100% GPU verification!")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default="build/des1_opt_bundle")
    b.add_argument("--arch", default=ARCH, help="nvcc SASS target, e.g. sm_75, sm_89, sm_120")
    b.add_argument("--variants", default="", help="comma-separated subset of variant names")
    v = sub.add_parser("verify")
    v.add_argument("--bundle", default="build/des1_opt_bundle")
    v.add_argument("--results", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        only = [v for v in a.variants.split(",") if v]
        build_all_and_bundle(ROOT / a.out, a.arch, only or None)
    else:
        verify_results(ROOT / a.bundle, ROOT / a.results)


if __name__ == "__main__":
    main()
