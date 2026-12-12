# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Compile S-box circuits with the real CUDA toolchain and inspect the SASS.

Each S-box body (as emitted by Circuit.to_vlut3) is wrapped in a
tiny kernel: load a1..a6 and out1..out4, run the body, store out1..out4.
vlut3 is inline-PTX lop3.b32 like JtR's opencl_sboxes.h. The kernel is
compiled for sm_75 (RTX 2080 Super) inside the desboxes-cuda container, and
we count LOP3 instructions and registers in the resulting SASS.

  docker build -t desboxes-cuda docker/
  python scripts/cuda_check.py            # best vs results/sat_baseline/s*_acc.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from desboxes.circuit import Circuit  # noqa: E402

IMAGE = "desboxes-cuda"
ARCH = "sm_75"

PRELUDE = r"""
typedef unsigned int vtype;
__device__ __forceinline__ vtype lop3_(vtype a, vtype b, vtype c, const unsigned imm);
#define vlut3(a, b, c, imm) ({ vtype r_; \
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r_) : "r"(a), "r"(b), "r"(c), "n"(imm)); r_; })
#define vxor(d, a, b) ((d) = (a) ^ (b))
"""

KERNEL = r"""
extern "C" __global__ void {name}(const vtype *__restrict__ in, vtype *__restrict__ io) {{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    vtype a1 = in[i * 6 + 0], a2 = in[i * 6 + 1], a3 = in[i * 6 + 2];
    vtype a4 = in[i * 6 + 3], a5 = in[i * 6 + 4], a6 = in[i * 6 + 5];
    vtype o1 = io[i * 4 + 0], o2 = io[i * 4 + 1], o3 = io[i * 4 + 2], o4 = io[i * 4 + 3];
    vtype *out1 = &o1, *out2 = &o2, *out3 = &o3, *out4 = &o4;
{body}
    io[i * 4 + 0] = o1; io[i * 4 + 1] = o2; io[i * 4 + 2] = o3; io[i * 4 + 3] = o4;
}}
"""


KERNEL_KEYXOR = r"""
extern "C" __global__ void {name}(const vtype *__restrict__ in, vtype *__restrict__ io) {{
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const vtype *x = in + i * 12, *k = in + i * 12 + 6;
    vtype a1 = x[0] ^ k[0], a2 = x[1] ^ k[1], a3 = x[2] ^ k[2];
    vtype a4 = x[3] ^ k[3], a5 = x[4] ^ k[4], a6 = x[5] ^ k[5];
    vtype o1 = io[i * 4 + 0], o2 = io[i * 4 + 1], o3 = io[i * 4 + 2], o4 = io[i * 4 + 3];
    vtype *out1 = &o1, *out2 = &o2, *out3 = &o3, *out4 = &o4;
{body}
    io[i * 4 + 0] = o1; io[i * 4 + 1] = o2; io[i * 4 + 2] = o3; io[i * 4 + 3] = o4;
}}
"""


def build_source(circuits: dict, key_xor: bool = False) -> str:
    parts = [PRELUDE]
    tmpl = KERNEL_KEYXOR if key_xor else KERNEL
    for name, c in circuits.items():
        parts.append(tmpl.format(name=name, body=c.to_vlut3(name)))
    return "\n".join(parts)


def compile_and_inspect(src: str, arch: str = ARCH) -> dict:
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        td = Path(td)
        (td / "k.cu").write_text(src)
        cmd = (
            f"nvcc -arch={arch} -cubin -O3 -Xptxas -v -o k.cubin k.cu 2> ptxas.txt && "
            f"cuobjdump -sass k.cubin > k.sass"
        )
        subprocess.run(
            ["docker", "run", "--rm", "-v", f"{td}:/work", IMAGE, "sh", "-c", cmd],
            check=True,
        )
        ptxas = (td / "ptxas.txt").read_text()
        sass = (td / "k.sass").read_text()
    regs = {m[0]: int(m[1]) for m in re.findall(
        r"Compiling entry function '(\w+)'.*?\n.*?Used (\d+) registers", ptxas, re.S)}
    stats = {}
    for m in re.finditer(r"Function : (\w+)\n(.*?)(?=\n\s*Function : |\Z)", sass, re.S):
        name, body = m.groups()
        ins = re.findall(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", body)
        stats[name] = {
            "lop3": sum(1 for i in ins if i.startswith("LOP3")),
            "instructions": len([i for i in ins if not i.startswith("NOP")]),
            "registers": regs.get(name),
            "sass": body,
        }
    return stats


def main():
    asm = json.loads((ROOT / "results/cgp_s5s3/assembled.json").read_text())
    best = [Circuit.from_dict(c) for c in asm["circuits"]]
    circuits = {}
    for s in range(8):
        circuits[f"best_s{s + 1}"] = best[s]
        p = ROOT / f"results/sat_baseline/s{s + 1}_acc.json"
        if p.exists():
            circuits[f"ours_s{s + 1}"] = Circuit.from_dict(json.loads(p.read_text())["circuit"])
    stats = compile_and_inspect(build_source(circuits))
    kstats = compile_and_inspect(build_source(circuits, key_xor=True))
    out = ROOT / "results/sass"
    out.mkdir(parents=True, exist_ok=True)
    tot = {"best": [0, 0, 0], "ours": [0, 0, 0]}
    print(f"{'kernel':10} {'model ops':>9} {'SASS LOP3':>9} {'+key XOR':>9} {'regs':>5}")
    for name, c in circuits.items():
        st, ks = stats[name], kstats[name]
        (out / f"{name}.sass").write_text(st["sass"])
        (out / f"{name}_keyxor.sass").write_text(ks["sass"])
        who = name.split("_")[0]
        tot[who][0] += c.acc_count()
        tot[who][1] += st["lop3"]
        tot[who][2] += ks["lop3"]
        print(f"{name:10} {c.acc_count():9} {st['lop3']:9} {ks['lop3']:9} {st['registers']:5}")
    for who, (m, s, k) in tot.items():
        print(f"{who:10} total model ops {m}, SASS LOP3 {s}, with key XOR inputs {k}")


if __name__ == "__main__":
    main()
