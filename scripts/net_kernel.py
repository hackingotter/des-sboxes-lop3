# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Emit whole-iteration netlists as CUDA kernels and compile them for sm_75.

The kernel has the shape of JtR's DES_bs_kernel_f.cl: keys copied to shared
memory (WORK_GROUP_SIZE > 0) or read from global, B[64] cleared, a
`#pragma unroll 1` loop of 25 iterations of the 16-round body + BIG_SWAP,
and the final store. The body is the netlist, one lop3 per gate.

Compares, per S-box set (`ours` SAT baseline vs `best` 3464 assembly):
the plain netlist and the whole-netlist LUT-mapped + eliminated variants.

  python scripts/net_kernel.py [--salt 0] [--wgs 64 0] [--maxrreg 0 128 96]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from desboxes import desnet, lutmap  # noqa: E402
from desboxes.circuit import Circuit  # noqa: E402
from cuda_env import ARCH, IMAGE, MISC_H, parse  # noqa: E402


def kernel_source(net: desnet.Netlist, name: str) -> str:
    L = net.num_leaves

    def ref(x):
        if x < desnet.NB:
            return f"B[{x}]"
        if x < L:
            return f"KEY({x - desnet.NB})"
        return f"t{x - L}"

    body = []
    for i, (a, b, c, imm) in enumerate(net.gates):
        body.append(f"\t\tvtype t{i} = lut3({ref(a)}, {ref(b)}, {ref(c)}, 0x{imm:02x});")
    # Netlist output o is the new B[o]; then BIG_SWAP (exchange halves).
    for i in range(64):
        body.append(f"\t\tvtype n{i} = {ref(net.outputs[(i + 32) % 64])};")
    for i in range(64):
        body.append(f"\t\tB[{i}] = n{i};")
    return f"""
__kernel void {name}(__global DES_bs_vector *des_bs_key, __global vtype *unchecked_hashes)
{{
	int section = get_global_id(0);
	int gws = get_global_size(0);
	int i;
	vtype B[64];
#if WORK_GROUP_SIZE > 0
	__local DES_bs_vector s_des_bs_key[56 * WORK_GROUP_SIZE];
	int s_key_offset = 56 * get_local_id(0);
	for (i = 0; i < 56; i++)
		s_des_bs_key[s_key_offset + i] = des_bs_key[section + i * gws];
	barrier(CLK_LOCAL_MEM_FENCE);
#define KEY(q) s_des_bs_key[(q) + s_key_offset]
#else
#define KEY(q) des_bs_key[section + (q) * gws]
#endif
	for (i = 0; i < 64; i++) B[i] = 0;
#pragma unroll 1
	for (int iterations = 24; iterations >= 0; --iterations) {{
{chr(10).join(body)}
	}}
	/* final BIG_SWAP */
	for (i = 0; i < 64; i++)
		unchecked_hashes[i * gws + section] = B[(i + 32) % 64];
}}
"""


def compile_many(sources: dict, wgs: int, maxrreg: int) -> dict:
    flag = f"-maxrregcount={maxrreg}" if maxrreg else ""
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        td = Path(td)
        cmds = []
        for name, src in sources.items():
            d = td / name
            d.mkdir()
            (d / "k.cu").write_text(MISC_H + src)
            cmds.append(
                f"(cd /work/{name} && nvcc -arch={ARCH} -cubin -O3 {flag} -DWORK_GROUP_SIZE={wgs} "
                f"-Xptxas -v -o k.cubin k.cu > ptxas.txt 2>&1 && cuobjdump -sass k.cubin > k.sass) &")
        subprocess.run(["docker", "run", "--rm", "-v", f"{td}:/work", IMAGE, "sh", "-c",
                        "\n".join(cmds) + "\nwait"], check=True)
        out = {}
        for name in sources:
            log = (td / name / "ptxas.txt").read_text()
            if not (td / name / "k.sass").exists():
                raise RuntimeError(f"{name}: compile failed\n{log[-3000:]}")
            out[name] = parse(log, (td / name / "k.sass").read_text())
    return out


def seeded_select(seed: int, p: float):
    """Deterministic per-gate coin flip (same answer on every pass and salt)."""
    import random

    return lambda i, cs: random.Random(seed * 1000003 + i).random() < p


# Elimination variants: (name, lutmap.eliminate kwargs). Fewer eliminations
# = more LOP3s but shorter live ranges. r224: from a seed/p search, the subset
# that kept ptxas (sm_75, WGS 64) at <= 224 regs (9 warps/SM, like JtR's _f)
# for salts 0, 77, 1234, 2048, 3001, 4095 -> 3907 LOP3 / 4305 instrs at salt 0.
VARIANTS = [
    ("r224", {"select": seeded_select(1, 0.60)}),
    ("e64", {"limit": 64}),
    ("e128", {"limit": 128}),
    ("e192", {"limit": 192}),
    ("c2", {"max_consumers": 2}),
    ("elim", {}),
]


def load_sets() -> dict:
    ours = [Circuit.from_dict(json.loads((ROOT / f"results/sat_baseline/s{s + 1}_acc.json").read_text())["circuit"])
            for s in range(8)]
    asm = json.loads((ROOT / "results/cgp_s5s3/assembled.json").read_text())
    best = [Circuit.from_dict(c) for c in asm["circuits"]]
    return {"ours": ours, "best": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", type=int, default=0)
    ap.add_argument("--wgs", type=int, nargs="+", default=[64, 0])
    ap.add_argument("--maxrreg", type=int, nargs="+", default=[0, 128, 96])
    a = ap.parse_args()
    sources, model = {}, {}
    for name, cs in load_sets().items():
        net = desnet.build(cs, a.salt)
        mapped = lutmap.mapped_netlist(net, lutmap.map_netlist(net))
        variants = [("plain", net)]
        for tag, kw in VARIANTS:
            opt = lutmap.eliminate(mapped, **kw)
            assert desnet.check(opt, a.salt, width=16)
            variants.append((tag, opt))
        for tag, n in variants:
            sources[f"{name}-{tag}"] = kernel_source(n, f"des_{name}_{tag}".replace("-", "_"))
            model[f"{name}-{tag}"] = len(n.gates)
    print(f"{'wgs':>3} {'maxr':>4} {'kernel':10} {'model':>5} {'regs':>4} {'spillST':>7} "
          f"{'spillLD':>7} {'LOP3':>5} {'instrs':>6}", flush=True)
    rows = []
    for wgs in a.wgs:
        for maxr in a.maxrreg:
            st = compile_many(sources, wgs, maxr)
            for name, s in st.items():
                rows.append({"salt": a.salt, "wgs": wgs, "maxrreg": maxr, "kernel": name,
                             "model": model[name], **s})
                print(f"{wgs:3} {maxr or '-':>4} {name:10} {model[name]:5} {s['regs']:4} "
                      f"{s['spill_st']:7} {s['spill_ld']:7} {s['lop3']:5} {s['instrs']:6}",
                      flush=True)
    (ROOT / "results/net_kernel.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
