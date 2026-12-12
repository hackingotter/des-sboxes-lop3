# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Build cubins for a real-GPU benchmark (run gpu_run.py on the GPU machine).

Kernels (all share the signature (uint *keys, uint *hashes) and compute 25
descrypt iterations from a zero block, salt 0):
  net-<set>-<variant>  whole-iteration netlists from scripts/net_kernel.py

  python scripts/gpu_build.py --out build/gpu [--wgs 64 0] [--maxrreg 0]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from desboxes import desnet, lutmap  # noqa: E402
from cuda_env import ARCH, IMAGE, MISC_H, parse  # noqa: E402
from net_kernel import VARIANTS, kernel_source, load_sets  # noqa: E402

NET = {"ours": ["plain", "elim", "r224", "c2", "e128"], "best": ["plain", "elim"]}


def sources() -> dict:
    """name -> (function name, k.cu text, extra header files)."""
    out = {}
    kw = dict(VARIANTS)
    for set_name, cs in load_sets().items():
        net = desnet.build(cs, 0)
        mapped = lutmap.mapped_netlist(net, lutmap.map_netlist(net))
        for v in NET[set_name]:
            n = net if v == "plain" else lutmap.eliminate(mapped, **kw[v])
            assert desnet.check(n, 0, width=16)
            fn = f"des_{set_name}_{v}"
            out[f"net-{set_name}-{v}"] = (fn, MISC_H + kernel_source(n, fn), {})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/gpu")
    ap.add_argument("--wgs", type=int, nargs="+", default=[64, 0])
    ap.add_argument("--maxrreg", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    srcs = sources()
    cmds, manifest = [], []
    for name, (fn, cu, hdrs) in srcs.items():
        for wgs in a.wgs:
            for mr in a.maxrreg:
                tag = f"{name}_w{wgs}" + (f"_r{mr}" if mr else "")
                d = out / "src" / tag
                d.mkdir(parents=True)
                (d / "k.cu").write_text(cu)
                for h, t in hdrs.items():
                    (d / h).write_text(t)
                flag = f"-maxrregcount={mr}" if mr else ""
                cmds.append(f"(cd /work/src/{tag} && nvcc -arch={ARCH} -cubin -O3 {flag} -I. "
                            f"-DWORK_GROUP_SIZE={wgs} -Xptxas -v -o ../../{tag}.cubin k.cu "
                            f"> ptxas.txt 2>&1 && cuobjdump -sass ../../{tag}.cubin > k.sass) &")
                manifest.append({"name": tag, "kernel": name, "func": fn, "wgs": wgs,
                                 "maxrreg": mr, "cubin": f"{tag}.cubin"})
    subprocess.run(["docker", "run", "--rm", "-v", f"{out}:/work", IMAGE, "sh", "-c",
                    "\n".join(cmds) + "\nwait"], check=True)
    for m in manifest:
        d = out / "src" / m["name"]
        if not (d / "k.sass").exists():
            raise RuntimeError(f"{m['name']}: compile failed\n{(d / 'ptxas.txt').read_text()[-3000:]}")
        m.update(parse((d / "ptxas.txt").read_text(), (d / "k.sass").read_text()))
        print(f"{m['name']:24} regs {m['regs']:3} spill {m['spill_st']:4} lop3 {m['lop3']:5} "
              f"instrs {m['instrs']:5}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
