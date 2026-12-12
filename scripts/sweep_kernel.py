# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Counter-sweep kernels: generate the 56 key vectors on-device instead of
loading them, so the per-thread shared-memory key copy disappears and the
key bits that are constant for the launch fold into the LOP3s.

Key assignment for thread `section`, lane `l` (0..31), compile-time `BASE`:
  bit q of the 56-bit key = lane bit q        for q in 0..4   (bitslice const)
                          = section bit q-5    for q in 5..4+L (per-thread)
                          = BASE bit q         for q >= 5+L    (compile const)
So only the L section bits are real runtime values; the 5 lane bits are
fixed bitslice masks and the top 56-(5+L) bits are literals the compiler
folds through the key XORs. L = log2(threads) is passed as -DSWEEP_LOG.

  sweep_source(net, name)   # emits one such kernel (reads SWEEP_LOG, BASE)
  sweep_keys(section, L, base) -> 56 key vectors, to check against the GPU
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from desboxes import desnet  # noqa: E402

LANE = (0xAAAAAAAA, 0xCCCCCCCC, 0xF0F0F0F0, 0xFF00FF00, 0xFFFF0000)


def sweep_source(net: desnet.Netlist, name: str) -> str:
    """A key-generating kernel. SWEEP_LOG (= log2 threads) and BASE are -D'd;
    constant key bits become literals so ptxas folds their XORs."""
    L = net.num_leaves

    def ref(x):
        if x < desnet.NB:
            return f"B[{x}]"
        if x < L:
            return f"K{x - desnet.NB}"
        return f"t{x - L}"

    # Which key leaves are actually referenced -> only emit those.
    used = {x - desnet.NB for g in net.gates for x in g[:3] if desnet.NB <= x < L}
    kdefs = []
    for q in sorted(used):
        if q < 5:
            kdefs.append(f"\t\tconst vtype K{q} = 0x{LANE[q]:08x}u;")
        else:
            # q-5 < SWEEP_LOG: per-thread section bit; else BASE bit (const).
            kdefs.append(
                f"#if {q - 5} < SWEEP_LOG\n"
                f"\t\tconst vtype K{q} = -(vtype)((section >> {q - 5}) & 1);\n"
                f"#else\n"
                f"\t\tconst vtype K{q} = ((BASE >> {q}ULL) & 1ULL) ? ~(vtype)0 : (vtype)0;\n"
                f"#endif")
    body = []
    for i, (a, b, c, imm) in enumerate(net.gates):
        body.append(f"\t\tvtype t{i} = lut3({ref(a)}, {ref(b)}, {ref(c)}, 0x{imm:02x});")
    for i in range(64):
        body.append(f"\t\tvtype n{i} = {ref(net.outputs[(i + 32) % 64])};")
    for i in range(64):
        body.append(f"\t\tB[{i}] = n{i};")
    return f"""
#ifndef BASE
#define BASE 0ULL
#endif
__kernel void {name}(__global DES_bs_vector *des_bs_key, __global vtype *unchecked_hashes)
{{
	int section = get_global_id(0);
	int gws = get_global_size(0);
	int i;
	vtype B[64];
	for (i = 0; i < 64; i++) B[i] = 0;
{chr(10).join(kdefs)}
#pragma unroll 1
	for (int iterations = 24; iterations >= 0; --iterations) {{
{chr(10).join(body)}
	}}
	for (i = 0; i < 64; i++)
		unchecked_hashes[i * gws + section] = B[(i + 32) % 64];
}}
"""


def sweep_keys(section: int, log_threads: int, base: int = 0) -> list:
    """The 56 key vectors this kernel builds for `section` (for checking)."""
    K = []
    for q in range(56):
        if q < 5:
            K.append(LANE[q])
        elif q - 5 < log_threads:
            K.append(0xFFFFFFFF if (section >> (q - 5)) & 1 else 0)
        else:
            K.append(0xFFFFFFFF if (base >> q) & 1 else 0)
    return K
